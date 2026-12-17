"""openpi ``PI0Pytorch`` (pi05) + subtask prediction, without modifying openpi.

Training (``forward``):
    The prefix is images + tokenized ``Task/State/Subtask`` text, where the subtask
    tokens are causal (``token_ar_mask``=1). One joint forward of PaliGemma + the
    action expert gives
      * the flow-matching loss on the action expert output (unchanged from openpi),
      * next-token cross-entropy on the subtask tokens (``token_loss_mask``) using
        PaliGemma's ``lm_head``.
    openpi's ``train_loop`` calls ``model(obs, actions).mean()``, so we return
    ``mse_per_element + subtask_loss_weight * ce`` whose mean is
    ``mse.mean() + w * ce``. Per-component metrics are buffered on the module.

Inference (``sample_actions``):
    If the observation already contains subtask tokens (``token_loss_mask`` set,
    i.e. the request carried a ``subtask``) they are used as-is. Otherwise the
    subtask is greedily decoded into the KV cache after the prefix, and the action
    expert then denoises against the extended cache. Decoded tokens are stored in
    ``self.last_subtask_tokens`` (B, T) for the policy wrapper to detokenize.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
import torch.nn.functional as F  # noqa: N812

import openpi.models_pytorch.pi0_pytorch as _pi0_pytorch
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing

make_att_2d_masks = _pi0_pytorch.make_att_2d_masks

# Captured before ``install`` swaps ``pi0_pytorch.PI0Pytorch`` for our subclass.
_BasePI0Pytorch = getattr(_pi0_pytorch, "_OriginalPI0Pytorch", _pi0_pytorch.PI0Pytorch)

EOS_ID = 1  # PaliGemma sentencepiece </s>


class PI05SubtaskPytorch(_BasePI0Pytorch):
    # Set by ``config.install`` (class attributes so openpi's constructors,
    # which only pass ``config``, still work).
    subtask_loss_weight: float = 0.1
    max_subtask_tokens: int = 24

    def __init__(self, config):
        super().__init__(config)
        self.last_subtask_tokens: Tensor | None = None
        self._metric_buffer: list[dict[str, Tensor]] = []

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _preprocess_full(self, observation, *, train: bool):
        obs = _preprocessing.preprocess_observation_pytorch(observation, train=train)
        lang_tokens = obs.tokenized_prompt
        ar = obs.token_ar_mask
        loss_mask = obs.token_loss_mask
        if ar is None:
            ar = torch.zeros_like(lang_tokens, dtype=torch.int32)
        if loss_mask is None:
            loss_mask = torch.zeros_like(lang_tokens, dtype=torch.bool)
        return (
            list(obs.images.values()),
            list(obs.image_masks.values()),
            lang_tokens,
            obs.tokenized_prompt_mask,
            ar,
            loss_mask.bool(),
            obs.state,
        )

    def _embed_prefix_with_ar(self, images, img_masks, lang_tokens, lang_masks, lang_ar):
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        num_lang = lang_tokens.shape[1]
        prefix_att_masks = torch.cat([prefix_att_masks[:, :-num_lang], lang_ar.to(torch.bool)], dim=1)
        return prefix_embs, prefix_pad_masks, prefix_att_masks

    def _lm_logits(self, hidden: Tensor) -> Tensor:
        lm_head = self.paligemma_with_expert.paligemma.lm_head
        return lm_head(hidden.to(lm_head.weight.dtype)).to(torch.float32)

    def pop_metrics(self) -> dict[str, float]:
        """Average and clear the buffered training metrics (call on the logging rank)."""
        if not self._metric_buffer:
            return {}
        keys = self._metric_buffer[0].keys()
        out = {k: float(torch.stack([m[k] for m in self._metric_buffer]).mean().item()) for k in keys}
        self._metric_buffer = []
        return out

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def forward(self, observation, actions, noise=None, time=None) -> Tensor:
        images, img_masks, lang_tokens, lang_masks, lang_ar, loss_mask, state = self._preprocess_full(
            observation, train=True
        )

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self._embed_prefix_with_ar(
            images, img_masks, lang_tokens, lang_masks, lang_ar
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (prefix_out, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return prefix_out, suffix_out

        prefix_out, suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

        # ---- flow matching (identical to openpi) ----
        suffix_out = suffix_out[:, -self.config.action_horizon :].to(dtype=torch.float32)
        v_t = self._apply_checkpoint(self.action_out_proj, suffix_out)
        mse = F.mse_loss(u_t, v_t, reduction="none")

        # ---- subtask next-token CE ----
        # Hidden state at language position i predicts token i+1.
        num_lang = lang_tokens.shape[1]
        lang_out = prefix_out[:, -num_lang:]
        targets = lang_tokens[:, 1:].long()
        sup = loss_mask[:, 1:] & lang_masks[:, 1:].bool()
        hidden = lang_out[:, :-1][sup]  # (N, width): only supervised positions -> cheap lm_head
        logits = self._apply_checkpoint(self._lm_logits, hidden)
        tgt = targets[sup]
        n_sup = sup.sum()
        if hidden.shape[0] > 0:
            ce = F.cross_entropy(logits, tgt, reduction="sum") / n_sup.clamp(min=1)
        else:
            ce = logits.sum() * 0.0  # keeps lm_head in the graph for DDP
        with torch.no_grad():
            correct = (logits.argmax(-1) == tgt).float()
            tok_acc = correct.mean() if correct.numel() else torch.zeros((), device=mse.device)
            # Whole-subtask exact match per sample.
            per_tok = torch.ones_like(sup, dtype=torch.float32)
            per_tok[sup] = correct
            has_sup = sup.any(dim=1)
            exact = (per_tok.prod(dim=1)[has_sup]).mean() if has_sup.any() else torch.zeros((), device=mse.device)

        if self.training:
            self._metric_buffer.append(
                {
                    "action_loss": mse.mean().detach(),
                    "subtask_loss": ce.detach(),
                    "subtask_token_acc": tok_acc,
                    "subtask_exact_match": exact,
                }
            )
            if len(self._metric_buffer) > 10_000:  # never logged (non-main rank): bound memory
                self._metric_buffer = self._metric_buffer[-1000:]

        return mse + self.subtask_loss_weight * ce

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def sample_actions(self, device, observation, noise=None, num_steps=10) -> Tensor:
        actions, tokens = self.sample_subtask_and_actions(device, observation, noise=noise, num_steps=num_steps)
        self.last_subtask_tokens = tokens
        return actions

    @torch.no_grad()
    def sample_subtask_and_actions(self, device, observation, noise=None, num_steps=10):
        """Returns (actions (B, H, action_dim), subtask tokens (B, T) or None if supplied)."""
        bsize = observation.state.shape[0]
        if noise is None:
            noise = self.sample_noise((bsize, self.config.action_horizon, self.config.action_dim), device)

        images, img_masks, lang_tokens, lang_masks, lang_ar, loss_mask, state = self._preprocess_full(
            observation, train=False
        )
        subtask_given = bool(loss_mask.any())

        prefix_embs, prefix_pad_masks, prefix_att_masks = self._embed_prefix_with_ar(
            images, img_masks, lang_tokens, lang_masks, lang_ar
        )
        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        (prefix_out, _), past_key_values = self.paligemma_with_expert.forward(
            attention_mask=self._prepare_attention_masks_4d(prefix_att_2d),
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        kv_pad_masks = prefix_pad_masks
        tokens_out = None
        if not subtask_given:
            kv_pad_masks, tokens_out = self._decode_subtask(prefix_out, prefix_pad_masks, past_key_values)

        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            v_t = self.denoise_step(state, kv_pad_masks, past_key_values, x_t, time.expand(bsize))
            x_t = x_t + dt * v_t
            time += dt
        return x_t, tokens_out

    def _decode_subtask(self, prefix_out, prefix_pad_masks, past_key_values):
        """Greedy decoding into ``past_key_values`` (DynamicCache, appended in place).

        Every generated token, including the final EOS, is fed through the model so
        the action expert sees the same context as in training. Samples that have
        finished keep feeding (masked-out) padding.
        """
        bsize = prefix_out.shape[0]
        device = prefix_out.device
        lm = self.paligemma_with_expert.paligemma.language_model
        width = prefix_out.shape[-1]

        # Logits at the last valid prefix position give the first subtask token.
        last_idx = prefix_pad_masks.long().cumsum(dim=1).argmax(dim=1)
        last_hidden = prefix_out[torch.arange(bsize, device=device), last_idx]
        tok = self._lm_logits(last_hidden).argmax(dim=-1)

        pad_masks = prefix_pad_masks
        done = torch.zeros(bsize, dtype=torch.bool, device=device)
        generated = []
        for _ in range(self.max_subtask_tokens):
            valid = ~done
            generated.append(torch.where(valid, tok, torch.zeros_like(tok)))
            emb = self.paligemma_with_expert.embed_language_tokens(tok[:, None]) * math.sqrt(width)
            position_ids = pad_masks.long().sum(dim=1, keepdim=True)  # next position = #valid so far
            # New query attends to all valid cached tokens and itself.
            keys = torch.cat([pad_masks, torch.ones(bsize, 1, dtype=torch.bool, device=device)], dim=1)
            attn = self._prepare_attention_masks_4d(keys[:, None, :])
            out = lm.forward(
                inputs_embeds=emb,
                attention_mask=attn,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
            pad_masks = torch.cat([pad_masks, valid[:, None]], dim=1)
            done = done | (tok == EOS_ID)
            if bool(done.all()):
                break
            tok = self._lm_logits(out.last_hidden_state[:, -1]).argmax(dim=-1)
        return pad_masks, torch.stack(generated, dim=1)
