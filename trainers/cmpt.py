"""
CMPT rebuilt as a bidirectional CLIP prompt framework.

Text -> vision: Class-aware Prompt Induction (CPI) uses class-conditioned text
cues as queries and image patch tokens as keys/values to produce live/fake
visual prompts. An optional sparse selector can keep a top-k subset of patches.

Vision -> text: Evidence-guided Context Refinement (ECR) sends patch evidence
back to the learnable text context as an instance-conditioned bias.
"""
import os.path as osp

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler
from dassl.data.datasets import build_dataset

from clip import clip
from util.utils_FAS import cross_entropy
from trainers.trainer_fas import TrainerX


class ClassAwarePromptInduction(nn.Module):
    """EOS/text-cue queried cross-attention over visual patch tokens."""

    def __init__(self, text_dim=512, visual_dim=768, num_heads=8, dropout=0.0):
        super().__init__()
        self.query_proj = nn.Linear(text_dim, visual_dim)
        self.key_proj = nn.Linear(visual_dim, visual_dim)
        self.value_proj = nn.Linear(visual_dim, visual_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=visual_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout,
        )
        self.out_proj = nn.Linear(visual_dim, visual_dim)
        self.norm = nn.LayerNorm(visual_dim)
        ### add by ajliu
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, text_cues, patch_tokens):
        """
        Args:
            text_cues: (2, D_t), live/fake text cues for the current layer.
            patch_tokens: (B, N, D_v), visual patch tokens.

        Returns:
            visual_prompts: (B, 2, D_v), live/fake visual prompts.
            attn_weights: (B, 2, N), attention maps over patches.
        """
        bsz = patch_tokens.shape[0]
        query = self.query_proj(text_cues).unsqueeze(0).expand(bsz, -1, -1)
        key = self.key_proj(patch_tokens)
        value = self.value_proj(patch_tokens)
        prompts, attn_weights = self.attn(
            query=query,
            key=key,
            value=value,
            need_weights=True,
            average_attn_weights=True,
        )
        prompts = self.norm(self.out_proj(prompts) + query)
        return prompts, attn_weights


class SparsePatchSelector(nn.Module):
    """Score patch tokens and keep a sparse top-k subset for CPI."""

    def __init__(self, visual_dim=768):
        super().__init__()
        hidden_dim = max(visual_dim // 2, 64)
        self.score = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, patch_tokens, topk_ratio):
        bsz, num_tokens, dim = patch_tokens.shape
        topk = max(1, min(num_tokens, int(num_tokens * topk_ratio)))
        scores = self.score(patch_tokens).squeeze(-1)
        topk_scores, topk_idx = torch.topk(scores, k=topk, dim=1)
        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, dim)
        selected_tokens = patch_tokens.gather(dim=1, index=gather_idx)
        selector_weights = patch_tokens.new_zeros(bsz, num_tokens)
        selector_weights.scatter_(1, topk_idx, F.softmax(topk_scores, dim=1))
        return selected_tokens, topk_idx, selector_weights


class SparseClassAwarePromptInduction(nn.Module):
    """Class-aware prompt induction with optional sparse patch selection."""

    def __init__(
        self,
        text_dim=512,
        visual_dim=768,
        num_heads=8,
        dropout=0.0,
        use_sparse_selector=False,
        topk_ratio=0.25,
    ):
        super().__init__()
        self.use_sparse_selector = use_sparse_selector
        self.topk_ratio = float(topk_ratio)
        self.selector = SparsePatchSelector(visual_dim=visual_dim) if use_sparse_selector else None
        self.induction = ClassAwarePromptInduction(
            text_dim=text_dim,
            visual_dim=visual_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

    def _select_patch_tokens(self, patch_tokens):
        if not self.use_sparse_selector:
            return patch_tokens, None, None
        return self.selector(patch_tokens, self.topk_ratio)

    def _scatter_attention(self, attn_weights, topk_idx, total_tokens):
        if topk_idx is None:
            return attn_weights
        dense_attn = attn_weights.new_zeros(attn_weights.shape[0], attn_weights.shape[1], total_tokens)
        scatter_idx = topk_idx.unsqueeze(1).expand(-1, attn_weights.shape[1], -1)
        dense_attn.scatter_(2, scatter_idx, attn_weights)
        return dense_attn

    def forward(self, text_cues, patch_tokens):
        total_tokens = patch_tokens.shape[1]
        selected_tokens, topk_idx, selector_weights = self._select_patch_tokens(patch_tokens)
        prompts, attn = self.induction(text_cues, selected_tokens)
        attn = self._scatter_attention(attn, topk_idx, total_tokens)
        aux = {"selector_weights": selector_weights}
        return prompts, attn, aux


class EvidenceGuidedContextRefinement(nn.Module):
    """Patch evidence refinement used for the vision -> text direction."""

    def __init__(self, visual_dim=768, text_dim=512, num_heads=8, dropout=0.0,
                 enabled=True):
        super().__init__()
        self.enabled = enabled

        self.text_proj = nn.Linear(text_dim, visual_dim)
        self.cross_attn_live = nn.MultiheadAttention(
            embed_dim=visual_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout,
        )
        self.cross_attn_fake = nn.MultiheadAttention(
            embed_dim=visual_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout,
        )
        self.output_proj = nn.Linear(visual_dim, visual_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, patch_tokens, text_cues):
        """
        Args:
            patch_tokens: (B, N, D_v)
            text_cues: (2, D_t), live/fake text cues

        Returns:
            routed patch evidence: (B, N, D_v)
        """
        if not self.enabled:
            return patch_tokens

        bsz = patch_tokens.shape[0]
        live_query = self.text_proj(text_cues[0:1]).unsqueeze(0).expand(bsz, -1, -1)
        fake_query = self.text_proj(text_cues[1:2]).unsqueeze(0).expand(bsz, -1, -1)

        live_context, live_attn = self.cross_attn_live(
            query=live_query,
            key=patch_tokens,
            value=patch_tokens,
            need_weights=True,
            average_attn_weights=True,
        )
        fake_context, fake_attn = self.cross_attn_fake(
            query=fake_query,
            key=patch_tokens,
            value=patch_tokens,
            need_weights=True,
            average_attn_weights=True,
        )
        live_evidence = live_context.expand(-1, patch_tokens.shape[1], -1) * live_attn.transpose(1, 2)
        fake_evidence = fake_context.expand(-1, patch_tokens.shape[1], -1) * fake_attn.transpose(1, 2)
        fused = 0.5 * (live_evidence + fake_evidence)

        return self.output_proj(fused)


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    design_details = {
        "trainer": "CMPT",
        "vision_depth": 0,
        "language_depth": 0,
        "vision_ctx": 0,
        "language_ctx": 0,
        "cmpt_ctx_length": cfg.TRAINER.CMPT.N_CTX,
        "cmpt_vtok_length": cfg.TRAINER.CMPT.N_VTOK,
        "use_mlp_adapter": bool(getattr(cfg.TRAINER.CMPT, "USE_MLP_ADAPTER", False)),
        "vit_adapter_list": list(getattr(cfg.TRAINER.CMPT, "MLP_ADAPTER_VISION_LAYERS", [])),
        "text_adapter_list": list(getattr(cfg.TRAINER.CMPT, "MLP_ADAPTER_TEXT_LAYERS", [])),
        "adapter_bottleneck": int(getattr(cfg.TRAINER.CMPT, "MLP_ADAPTER_BOTTLENECK", 64)),
        "adapter_dropout": float(getattr(cfg.TRAINER.CMPT, "MLP_ADAPTER_DROPOUT", 0.1)),
        "adapter_scalar": float(getattr(cfg.TRAINER.CMPT, "MLP_ADAPTER_SCALAR", 0.1)),
    }
    model = clip.build_model(state_dict or model.state_dict(), design_details)
    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, prompt_learner):
        tokenized_prompts = tokenized_prompts.to(prompts.device)
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer([x, prompt_learner, 0])[0]
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        row_idx = torch.arange(x.shape[0], device=x.device)
        x = x[row_idx, tokenized_prompts.argmax(dim=-1)]
        x = x @ self.text_projection
        return x


class MultiModalPromptLearner(nn.Module):
    def __init__(self, cfg, device, classnames, clip_model):
        super().__init__()
        self.device = device
        self.n_cls = len(classnames)
        self.n_ctx = cfg.TRAINER.CMPT.N_CTX
        self.n_vtok = cfg.TRAINER.CMPT.N_VTOK
        self.compound_prompts_depth = cfg.TRAINER.CMPT.PROMPT_DEPTH

        assert self.compound_prompts_depth >= 1, "CMPT.PROMPT_DEPTH should be >= 1"
        assert self.n_cls == self.n_vtok, (
            f"CMPT expects N_VTOK ({self.n_vtok}) to equal the class count "
            f"({self.n_cls}) so visual prompts are [live, fake]."
        )

        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        vis_dim = clip_model.visual.ln_post.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize, (
            f"cfg_imsize ({cfg_imsize}) must equal clip_imsize ({clip_imsize})"
        )

        self.ctx_dim = ctx_dim
        self.vis_dim = vis_dim
        self.use_cpi = getattr(cfg.TRAINER.CMPT, "USE_CPI", True)
        self.use_ecr = getattr(cfg.TRAINER.CMPT, "USE_ECR", True)
        self.use_cpi_sparse_selector = bool(getattr(cfg.TRAINER.CMPT, "USE_CPI_SPARSE_SELECTOR", False))
        self.cpi_topk_ratio = float(getattr(cfg.TRAINER.CMPT, "CPI_TOPK_RATIO", 0.25))
        cpi_alpha_init = getattr(cfg.TRAINER.CMPT, "CPI_ALPHA_INIT", 0.1)
        self.ecr_pool = getattr(cfg.TRAINER.CMPT, "ECR_POOL", "topk")
        self.ecr_topk_ratio = getattr(cfg.TRAINER.CMPT, "ECR_TOPK_RATIO", 0.1)
        ecr_alpha_init = getattr(cfg.TRAINER.CMPT, "ECR_ALPHA_INIT", 0.1)

        ctx_init = cfg.TRAINER.CMPT.CTX_INIT
        if ctx_init and self.n_ctx <= 4:
            ctx_init = ctx_init.replace("_", " ")
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + self.n_ctx, :]
            prompt_prefix = ctx_init
        else:
            ctx_vectors = torch.empty(self.n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * self.n_ctx)

        self.ctx = nn.Parameter(ctx_vectors)
        visual_ctx = torch.empty(self.n_vtok, vis_dim, dtype=dtype)
        nn.init.normal_(visual_ctx, std=0.02)
        self.visual_ctx = nn.Parameter(visual_ctx)

        self.compound_prompts_text = nn.ParameterList(
            [nn.Parameter(torch.empty(self.n_ctx, ctx_dim))
             for _ in range(self.compound_prompts_depth - 1)]
        )
        for prompt in self.compound_prompts_text:
            nn.init.normal_(prompt, std=0.02)
        self.compound_prompts_visual = nn.ParameterList(
            [nn.Parameter(torch.empty(self.n_vtok, vis_dim))
             for _ in range(self.compound_prompts_depth - 1)]
        )
        for prompt in self.compound_prompts_visual:
            nn.init.normal_(prompt, std=0.02)

        self.prompt_induction = SparseClassAwarePromptInduction(
            text_dim=ctx_dim,
            visual_dim=vis_dim,
            use_sparse_selector=self.use_cpi_sparse_selector,
            topk_ratio=self.cpi_topk_ratio,
        )
        self.ecr_module = EvidenceGuidedContextRefinement(
            visual_dim=vis_dim,
            text_dim=ctx_dim,
            enabled=self.use_ecr,
        )
        self.register_buffer("cpi_alpha", torch.tensor(float(cpi_alpha_init), dtype=dtype))
        self.register_buffer("ecr_alpha", torch.tensor(float(ecr_alpha_init), dtype=dtype))
        self.ecr_pool_score = nn.Linear(vis_dim, 1)
        self.proj_v2t = nn.Linear(vis_dim, ctx_dim)
        nn.init.zeros_(self.proj_v2t.bias)
        self.compound_prompt_v2tProjections = nn.ModuleList(
            [nn.Linear(vis_dim, ctx_dim) for _ in range(self.compound_prompts_depth - 1)]
        )
        for projection in self.compound_prompt_v2tProjections:
            nn.init.zeros_(projection.bias)

        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx:, :])
        self.register_buffer("base_embedding", embedding)
        self.register_buffer("tokenized_prompts", tokenized_prompts)

        eot_idx = tokenized_prompts.argmax(dim=-1)
        # The raw EOS embedding is identical for live/fake before the text
        # transformer. For the shallow visual prompt we therefore seed CPI with
        # the final class-name token; deeper layers use real EOS states from the
        # text transformer hooks in clip/model.py.
        class_idx = torch.clamp(eot_idx - 2, min=0)
        self.register_buffer("shallow_class_idx", class_idx)

        self.class_cues = {}
        self.semantic_biases = {}
        self.cross_attn_maps = {}
        self.cpi_aux_maps = {}
        self.visual_prompt_cache = {}
        self.to(dtype=dtype)

    def reset_cache(self):
        self.class_cues.clear()
        self.semantic_biases.clear()
        self.cross_attn_maps.clear()
        self.cpi_aux_maps.clear()
        self.visual_prompt_cache.clear()

    def get_shallow_class_cues(self):
        idx = self.shallow_class_idx.to(self.base_embedding.device)
        class_token_embed = self.base_embedding[torch.arange(self.n_cls, device=idx.device), idx]
        return class_token_embed

    def construct_prompts(self, ctx, prefix, suffix):
        return torch.cat([prefix, ctx, suffix], dim=1)

    def _make_text_prompts(self, ctx_tokens):
        prefix = self.token_prefix
        suffix = self.token_suffix
        if ctx_tokens.dim() == 2:
            ctx_tokens = ctx_tokens.unsqueeze(0).expand(self.n_cls, -1, -1)
        return self.construct_prompts(ctx_tokens, prefix, suffix)

    def _pool_evidence(self, evidence):
        if self.ecr_pool == "mean":
            return evidence.mean(dim=1)
        if self.ecr_pool == "topk":
            scores = self.ecr_pool_score(evidence).squeeze(-1)
            topk = max(1, int(evidence.shape[1] * self.ecr_topk_ratio))
            _, index = torch.topk(scores, k=topk, dim=1)
            gather_index = index.unsqueeze(-1).expand(-1, -1, evidence.shape[-1])
            return evidence.gather(dim=1, index=gather_index).mean(dim=1)
        if self.ecr_pool == "attn":
            weights = F.softmax(self.ecr_pool_score(evidence).squeeze(-1), dim=1)
            return torch.sum(evidence * weights.unsqueeze(-1), dim=1)
        raise ValueError(f"Unknown ECR_POOL: {self.ecr_pool}")

    def _make_text_bias(self, patch_tokens, text_cues, projection):
        if not self.use_ecr:
            zero_bias = patch_tokens.new_zeros(patch_tokens.shape[0], self.ctx_dim)
            return zero_bias, None
        evidence = self.ecr_module(patch_tokens, text_cues)
        pooled = self._pool_evidence(evidence)
        bias = self.ecr_alpha * projection(pooled)
        return bias, evidence

    def _base_visual_prompts(self, patch_embedding, counter):
        if counter == -1:
            prompts = self.visual_ctx
        else:
            prompts = self.compound_prompts_visual[counter]
        return prompts.unsqueeze(0).expand(patch_embedding.shape[0], -1, -1)

    def _cpi_scale(self):
        return self.cpi_alpha

    def forward(self, patch_embedding=None, eot_features=None, counter=-1):
        layer_id = counter + 1
        # Deeper text layers can pass in class cues explicitly; if they do,
        # cache them for the matching vision layer at the same depth.
        if eot_features is not None:
            self.class_cues[layer_id] = eot_features

        if counter == -1:
            self.class_cues[layer_id] = self.get_shallow_class_cues()

        # When patch tokens are available, build the vision prompt for this
        # layer and, if ECR is enabled, extract routed evidence for text bias.
        if patch_embedding is not None:
            base_visual_prompts = self._base_visual_prompts(patch_embedding, counter)
            if self.use_cpi:
                cpi_prompts, attn, cpi_aux = self.prompt_induction(self.class_cues[layer_id], patch_embedding)
                visual_prompts = base_visual_prompts + self._cpi_scale() * cpi_prompts
                self.cross_attn_maps[layer_id] = attn
                self.cpi_aux_maps[layer_id] = cpi_aux
            else:
                visual_prompts = base_visual_prompts
            self.visual_prompt_cache[layer_id] = visual_prompts
            bias, routed = self._make_text_bias(patch_embedding, self.class_cues[layer_id], self.proj_v2t)
            if routed is not None:
                self.semantic_biases[layer_id] = routed
    
        # Shallow mode initializes both branches together and returns the first
        # text prompt plus the first visual prompt tokens.
        if counter == -1:
            ctx_text = self.ctx
            if self.use_ecr and bias is not None:
                ctx_text = ctx_text + bias
            prompts_text = self._make_text_prompts(ctx_text)
            return prompts_text, visual_prompts

        # Deeper vision layers only consume the visual prompt tokens.
        if patch_embedding is not None:
            return visual_prompts
        
        # Deeper text layers only need the updated text-side context tokens.
        ctx_text = self.compound_prompts_text[counter]
        if self.use_ecr and (layer_id in self.semantic_biases):
            routed = self.semantic_biases[layer_id]
            pooled = self._pool_evidence(routed)
            bias = self.ecr_alpha * self.compound_prompt_v2tProjections[counter](pooled)
            ctx_text = ctx_text + bias
        return ctx_text.unsqueeze(0).expand(self.n_cls, -1, -1)


class CustomCLIP(nn.Module):
    def __init__(self, cfg, device, classnames, clip_model):
        super().__init__()
        self.prompt_learner = MultiModalPromptLearner(cfg, device, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.use_cpi_separation = bool(getattr(cfg.TRAINER.CMPT, "USE_CPI_SEPARATION", False))
        self.cpi_separation_weight = float(getattr(cfg.TRAINER.CMPT, "CPI_SEPARATION_WEIGHT", 0.05))
        self.use_cpi_attn_reg = bool(getattr(cfg.TRAINER.CMPT, "USE_CPI_ATTN_REG", False))
        self.cpi_attn_sparsity_weight = float(getattr(cfg.TRAINER.CMPT, "CPI_ATTN_SPARSITY_WEIGHT", 0.01))
        self.cpi_attn_diversity_weight = float(getattr(cfg.TRAINER.CMPT, "CPI_ATTN_DIVERSITY_WEIGHT", 0.01))
        self.label_smoothing = float(getattr(cfg.TRAINER.CMPT, "LABEL_SMOOTHING", 0.0))
        self.latest_losses = {}

    def _initial_patch_tokens(self, image):
        patch_tokens = self.image_encoder.conv1(image.type(self.dtype))
        patch_tokens = patch_tokens.reshape(patch_tokens.shape[0], patch_tokens.shape[1], -1)
        patch_tokens = patch_tokens.permute(0, 2, 1)
        pos = self.image_encoder.positional_embedding[1:, :].to(patch_tokens.dtype)
        patch_tokens = patch_tokens + pos
        return self.image_encoder.ln_pre(patch_tokens)

    def _compute_cpi_separation_score(self):
        layer_prompts = self.prompt_learner.visual_prompt_cache
        if not layer_prompts:
            return None

        scores = []
        for layer_id in sorted(layer_prompts):
            prompts = layer_prompts[layer_id]
            if prompts.shape[1] < 2:
                continue
            live_prompt = prompts[:, 0, :]
            fake_prompt = prompts[:, 1, :]
            score = 1.0 - F.cosine_similarity(live_prompt, fake_prompt, dim=-1)
            scores.append(score.mean())

        if not scores:
            return None
        return torch.stack(scores).mean()

    def _compute_cpi_attention_regularization(self):
        attn_maps = self.prompt_learner.cross_attn_maps
        if not attn_maps:
            return None, None, None

        entropy_terms = []
        overlap_terms = []
        eps = 1e-6
        for layer_id in sorted(attn_maps):
            attn = attn_maps[layer_id].float()
            probs = attn.clamp_min(eps)
            entropy = -(probs * probs.log()).sum(dim=-1).mean()
            if attn.shape[1] >= 2:
                overlap = (attn[:, 0, :] * attn[:, 1, :]).sum(dim=-1).mean()
            else:
                overlap = attn.new_tensor(0.0)
            entropy_terms.append(entropy)
            overlap_terms.append(overlap)

        if not entropy_terms:
            return None, None, None

        entropy_loss = torch.stack(entropy_terms).mean()
        overlap_loss = torch.stack(overlap_terms).mean()
        reg_loss = (
            self.cpi_attn_sparsity_weight * entropy_loss
            + self.cpi_attn_diversity_weight * overlap_loss
        )
        return reg_loss, entropy_loss, overlap_loss

    def forward(self, image, label=None):
        self.prompt_learner.reset_cache()
        self.latest_losses = {}
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        with torch.no_grad():
            patch_tokens = self._initial_patch_tokens(image)

        prompts_text, prompts_vision = self.prompt_learner(
            patch_embedding=patch_tokens,
            eot_features=None,
            counter=-1,
        )

        # This warm-up text pass fills layer-wise text cue caches used by the
        # visual transformer. Keeping gradients here lets visual-side losses
        # update the prompt context through CPI's text-query path.
        self.text_encoder(prompts_text, tokenized_prompts, self.prompt_learner) 

        image_features = self.image_encoder(image.type(self.dtype), prompts_vision, self.prompt_learner)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        text_features = self.text_encoder(prompts_text, tokenized_prompts, self.prompt_learner)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    
        logits = logit_scale * image_features @ text_features.t()
        if self.prompt_learner.training:
            ce_loss = F.cross_entropy(logits, label, label_smoothing=self.label_smoothing)
            total_loss = ce_loss
            self.latest_losses["loss_ce"] = ce_loss.detach().item()

            if self.use_cpi_separation:
                sep_score = self._compute_cpi_separation_score()
                if sep_score is not None:
                    total_loss = total_loss - self.cpi_separation_weight * sep_score
                    self.latest_losses["cpi_sep_score"] = sep_score.detach().item()

            if self.use_cpi_attn_reg:
                attn_reg_loss, entropy_loss, overlap_loss = self._compute_cpi_attention_regularization()
                if attn_reg_loss is not None:
                    total_loss = total_loss + attn_reg_loss
                    self.latest_losses["cpi_attn_reg"] = attn_reg_loss.detach().item()
                    self.latest_losses["cpi_attn_entropy"] = entropy_loss.detach().item()
                    self.latest_losses["cpi_attn_overlap"] = overlap_loss.detach().item()

            self.latest_losses["loss_total"] = total_loss.detach().item()
            return logits, total_loss
        return logits


@TRAINER_REGISTRY.register()
class CMPT(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.CMPT.PREC in ["fp16", "fp32", "amp"]

    def build_data_loader(self):
        dataset = build_dataset(self.cfg)
        self.train_loader_x = dataset.train_loader
        self.val_loader = dataset.dev_loader
        self.test_loader = dataset.test_loader
        self.lab2cname = dataset.lab2cname
        self.classnames = dataset.classnames

    def build_model(self):
        cfg = self.cfg
        self.device = torch.device("cuda:%d" % cfg.TRAINER.GPU[0])
        self.prec = cfg.TRAINER.CMPT.PREC

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        if self.prec in ["fp32", "amp"]:
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, self.device, self.classnames, clip_model)

        print("Turning off gradients in both the image and the text encoder")
        use_mlp_adapter = bool(getattr(cfg.TRAINER.CMPT, "USE_MLP_ADAPTER", False))
        for name, param in self.model.named_parameters():
            is_prompt_param = "prompt_learner" in name
            is_adapter_param = use_mlp_adapter and ".adapter." in name
            param.requires_grad_(is_prompt_param or is_adapter_param)

        enabled = [name for name, param in self.model.named_parameters() if param.requires_grad]
        print("Parameters to be updated:")
        for name in enabled:
            print(name)

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("MultiModalPromptLearner", self.model, self.optim, self.sched)
        self.scaler = GradScaler() if self.prec == "amp" else None

    def forward_backward(self, batch):
        xy_r, xy_l, _ = self.parse_batch_train(batch)
        bsz = xy_r.size(0)
        self.optim.zero_grad()

        total_loss = 0.0
        total_acc = 0.0
        extra_loss_sums = {}
        for i in range(bsz):
            inputs = xy_r[i:i + 1]
            targets = xy_l[i:i + 1]
            if self.prec == "amp":
                with autocast():
                    logits, loss = self.model(inputs, targets)
                self.scaler.scale(loss / bsz).backward()
            else:
                logits, loss = self.model(inputs, targets)
                (loss / bsz).backward()

            total_loss += loss.item()
            total_acc += cross_entropy(logits, targets)[0]
            for key, value in getattr(self.model, "latest_losses", {}).items():
                extra_loss_sums[key] = extra_loss_sums.get(key, 0.0) + float(value)

        if self.prec == "amp":
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            self.optim.step()

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        loss_summary = {"loss": total_loss / bsz, "acc": total_acc / bsz}
        for key, value in extra_loss_sums.items():
            loss_summary[key] = value / bsz
        return loss_summary

    def model_inference(self, batch):
        logits = []
        for image in batch:
            if self.prec == "amp":
                with autocast():
                    logit = self.model(image)
            else:
                logit = self.model(image)
            logits.append(logit)
        return sum(logits) / len(logits)

    def parse_batch_train(self, batch):
        x_r = batch["X_R"].to(self.device)
        x_l = batch["X_L"].to(self.device)
        x_d = batch["X_D"].to(self.device)
        y_r = batch["Y_R"].to(self.device)
        y_l = batch["Y_L"].to(self.device)
        y_d = batch["Y_D"].to(self.device)
        return torch.cat([x_r, y_r], dim=0), torch.cat([x_l, y_l], dim=0), torch.cat([x_d, y_d], dim=0)

    def parse_batch_test(self, batch):
        frame1 = batch["frame1"].to(self.device)
        frame2 = batch["frame2"].to(self.device)
        label = batch["label"].to(self.device)
        return [frame1, frame2], label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return
        names = self.get_model_names()
        model_file = "model-best.pth.tar"
        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)
        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError(f'Model not found at "{model_path}"')
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]
            for key in [
                "prompt_learner.token_prefix",
                "prompt_learner.token_suffix",
                "prompt_learner.base_embedding",
                "prompt_learner.tokenized_prompts",
                "prompt_learner.shallow_class_idx",
                "token_prefix",
                "token_suffix",
                "tokenized_prompts",
            ]:
                state_dict.pop(key, None)
            print(f'Loading weights to {name} from "{model_path}" (epoch = {epoch})')
            self._models[name].load_state_dict(state_dict, strict=False)
