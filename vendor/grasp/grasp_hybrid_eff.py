"""
GRASP Hybrid + Efficiency Reward (hybrid_eff)

Adds an efficiency bonus on top of `grasp_hybrid`. Encourages the agent
to commit to an answer earlier when it can do so correctly, without
sacrificing retrieval quality.

Reward components
-----------------
  R_A   : Token-level F1 of <answer> vs gold              (0 - 1.0)
  R_E   : Set-level F1 of read_chunk titles vs gold       weight 0.7  (max 0.7)
  R_T   : 0.15 if (semantic surfaced gold) AND (keyword surfaced gold)
          0.00 otherwise                                   (max 0.15)
  R_eff : 0.15 × (max_turns - turns_used) / max_turns,
          conditioned on r_a > 0.5                         (max ~0.135)

Total reward range: [0, ~2.0]

Design rationale (vs grasp_hybrid)
---------------------------------------
  - R_E weight reduced 1.0 → 0.7 to free reward budget for efficiency.
    R_E is still the bootstrap handhold for early training; reducing 30%
    is a tradeoff vs explicit efficiency pressure.
  - R_eff rewards correct trajectories that finished in fewer turns.
    Gated on r_a > 0.5 so the model can't earn this by rushing wrong answers.
  - turns_used = len(tool_interact_info) includes the final <answer>.
  - Smooth (no cliff). Differences within a GRPO group of correct trajectories
    create gradient toward shorter trajectories.

Spam penalty on R_A: if >10 `</answer>` tags, cap R_A at 0.25.
"""
import json
import os
import random
import re
import string
from collections import defaultdict, Counter
from typing import List

import numpy as np
import torch

from verl import DataProto
from verl.workers.reward_manager.registry import register


# ── Reward weights ─────────────────────────────────────────────────────────────
W_R_E    = 0.7    # weight applied to R_E (F1 score 0-1) → max 0.7
W_HYBRID = 0.15   # awarded iff both tools surface gold
W_R_EFF  = 0.15   # max efficiency bonus (full credit when answer is correct in 1 turn)
MAX_TURNS = 10    # must match actor_rollout_ref.agent.max_turns in the training script
RA_GATE   = 0.5   # r_eff only fires when r_a > this threshold


# ── Text normalization ─────────────────────────────────────────────────────────

def _normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(ch for ch in s if ch not in string.punctuation)
    return ' '.join(s.split())


def _compute_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = _normalize(prediction).split()
    gt_tokens   = _normalize(ground_truth).split()
    if not gt_tokens:
        return 1.0 if not pred_tokens else 0.0
    if not pred_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall    = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def _ra_f1_check(prediction: str, golden_answers) -> float:
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    if not golden_answers:
        return 0.0
    return max(_compute_f1_score(prediction, a) for a in golden_answers)


def _extract_answer(text: str):
    matches = list(re.finditer(r"<answer>(.*?)</answer>", text, re.DOTALL))
    if not matches:
        return None
    return matches[-1].group(1).strip()


# ── Title extraction ──────────────────────────────────────────────────────────
_READ_CHUNK_TITLE_RE = re.compile(r'\[Chunk ID:\s*\d+\s*\|\s*Title:\s*(.+?)\]')
_SEARCH_HEADER_RE = re.compile(
    r'Chunk ID:\s*\d+\s*\|\s*Title:\s*(.+?)'
    r'(?:\s*\|\s*\d+\s+sentences|\s*\(Similarity:)',
    re.MULTILINE,
)


def _titles_from_read_chunk_calls(tool_interact_info: list) -> set:
    titles = set()
    for info in tool_interact_info:
        if "</read_chunk>" not in info.get("action", ""):
            continue
        obs = info.get("obs", info.get("observation", ""))
        for m in _READ_CHUNK_TITLE_RE.finditer(obs):
            titles.add(_normalize(m.group(1).strip()))
    return titles


def _titles_from_search_obs(obs: str) -> List[str]:
    return [_normalize(m.group(1).strip()) for m in _SEARCH_HEADER_RE.finditer(obs)]


# ── Per-tool gold surfacing (search-only) ─────────────────────────────────────

def _gold_surfaced_by(tool_interact_info: list, gt_titles: set, action_tag: str) -> set:
    """Gold titles surfaced in any result of `action_tag` search."""
    surfaced = set()
    for info in tool_interact_info:
        if action_tag not in info.get("action", ""):
            continue
        obs = info.get("obs", info.get("observation", ""))
        for t in _titles_from_search_obs(obs):
            if t in gt_titles:
                surfaced.add(t)
    return surfaced


# ── Doc coverage F1 ───────────────────────────────────────────────────────────

def _doc_coverage_f1(retrieved: set, ground_truth: set) -> float:
    if not ground_truth:
        return 1.0
    if not retrieved:
        return 0.0
    tp = len(retrieved & ground_truth)
    precision = tp / len(retrieved)
    recall    = tp / len(ground_truth)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ── Reward Manager ─────────────────────────────────────────────────────────────

@register("grasp_hybrid_eff")
class GRASPHybridEffRewardManager:
    """
    Hybrid retrieval reward + turn efficiency bonus.
        R = R_A + W_R_E * R_E + R_T + R_eff
        R_T   = W_HYBRID if both tools surfaced gold, else 0.
        R_eff = W_R_EFF * (MAX_TURNS - turns_used) / MAX_TURNS  if r_a > RA_GATE else 0.
    """
    name = "grasp_hybrid_eff"

    def __init__(self, tokenizer=None, num_examine=1, **kwargs):
        if tokenizer is None:
            from transformers import AutoTokenizer
            # Fallback tokenizer when none is passed in. Defaults to 3B for
            # backward-compat; override via REWARD_TOKENIZER env var (e.g. the
            # 7B training script exports "Qwen/Qwen2.5-7B-Instruct").
            fallback_model = os.environ.get("REWARD_TOKENIZER", "Qwen/Qwen2.5-3B-Instruct")
            tokenizer = AutoTokenizer.from_pretrained(fallback_model)
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self._traj_log_path = os.environ.get("TRAJ_LOG_FILE")
        self._step_file     = os.environ.get("GLOBAL_STEP_FILE")
        self._call_count = 0

    @staticmethod
    def _extract_question(prompt_str: str) -> str:
        m = re.search(r'Question:\s*(.+?)(?:<\|im_end\|>|$)', prompt_str, re.DOTALL)
        if m:
            return m.group(1).strip()[:300]
        turns = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt_str, re.DOTALL)
        if turns:
            return turns[-1].strip()[-300:]
        return prompt_str[-200:].strip()

    @staticmethod
    def _summarise_tool_calls(tool_interact_info: list) -> list:
        calls = []
        for info in tool_interact_info:
            action = info.get("action", "")
            if "</semantic_search>" in action:
                m = re.search(r"<semantic_search>(.*?)</semantic_search>", action, re.DOTALL)
                calls.append({"tool": "semantic_search", "query": m.group(1).strip() if m else ""})
            elif "</keyword_search>" in action:
                m = re.search(r"<keyword_search>(.*?)</keyword_search>", action, re.DOTALL)
                calls.append({"tool": "keyword_search", "query": m.group(1).strip() if m else ""})
            elif "</read_chunk>" in action:
                m = re.search(r"<read_chunk>(.*?)</read_chunk>", action, re.DOTALL)
                calls.append({"tool": "read_chunk", "chunk_id": m.group(1).strip() if m else ""})
            elif "</answer>" in action:
                m = re.search(r"<answer>(.*?)</answer>", action, re.DOTALL)
                calls.append({"tool": "answer", "text": m.group(1).strip() if m else ""})
        return calls

    def _read_global_step(self, data: "DataProto") -> int:
        meta_step = (data.meta_info or {}).get("global_steps")
        if meta_step is not None:
            try:
                return int(meta_step)
            except (TypeError, ValueError):
                pass
        if self._step_file:
            try:
                return int(open(self._step_file).read().strip())
            except (OSError, ValueError):
                pass
        return self._call_count

    def _write_traj_log(self, entries: list):
        if not self._traj_log_path or not entries:
            return
        with open(self._traj_log_path, "a", buffering=1) as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")

    def __call__(self, data: DataProto, return_dict=False):
        self._call_count += 1
        current_step = self._read_global_step(data)
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        already_printed = {}
        traj_entries: list = []

        for i in range(len(data)):
            item = data[i]

            prompt_ids = item.batch["prompts"]
            prompt_len = prompt_ids.shape[-1]
            valid_prompt_len = item.batch["attention_mask"][:prompt_len].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_len:]

            response_ids = item.batch["responses"]
            valid_response_len = item.batch["attention_mask"][prompt_len:].sum()
            valid_response_ids = response_ids[:valid_response_len]

            prompt_str   = self.tokenizer.decode(valid_prompt_ids)
            response_str = self.tokenizer.decode(valid_response_ids)
            seq_str      = prompt_str + response_str
            question_str = self._extract_question(prompt_str)

            if "reward_model" in item.non_tensor_batch:
                ground_truth = item.non_tensor_batch["reward_model"]["ground_truth"]
            else:
                ground_truth = item.non_tensor_batch.get("ground_truth", {})

            target_answers    = ground_truth.get("target", [])
            supporting_titles: List[str] = ground_truth.get("supporting_titles", [])
            gt_titles = {_normalize(t) for t in supporting_titles}

            # R_A: answer F1 with spam cap
            answer      = _extract_answer(seq_str)
            open_count  = seq_str.count("<answer>")
            close_count = seq_str.count("</answer>")
            if answer is None:
                r_a = 0.0
            else:
                r_a = _ra_f1_check(answer, target_answers)
                if open_count > 10 or close_count > 10:
                    r_a = min(r_a, 0.25)

            # R_E: document coverage F1 from read_chunk calls (unweighted F1, weight applied below)
            tool_interact_info = item.non_tensor_batch.get("tool_interact_info", [])
            retrieved_titles   = _titles_from_read_chunk_calls(tool_interact_info)
            r_e = _doc_coverage_f1(retrieved_titles, gt_titles)

            # R_T: hybrid retrieval — both tools must surface gold
            sem_surfaced = _gold_surfaced_by(tool_interact_info, gt_titles, "</semantic_search>")
            kw_surfaced  = _gold_surfaced_by(tool_interact_info, gt_titles, "</keyword_search>")
            both_hit = bool(sem_surfaced) and bool(kw_surfaced)
            r_t = W_HYBRID if both_hit else 0.0

            # R_eff: turn efficiency bonus, gated on r_a > 0.5
            turns_used = len(tool_interact_info)
            if r_a > RA_GATE:
                turns_norm = max(0.0, (MAX_TURNS - turns_used) / MAX_TURNS)
                r_eff = W_R_EFF * turns_norm
            else:
                r_eff = 0.0

            total = r_a + W_R_E * r_e + r_t + r_eff

            length_i = item.batch["attention_mask"][prompt_len:].sum().item()
            reward_tensor[i, length_i - 1] = total

            reward_extra_info["r_a"].append(r_a)
            reward_extra_info["r_e"].append(r_e)
            reward_extra_info["r_t"].append(r_t)
            reward_extra_info["r_eff"].append(r_eff)
            reward_extra_info["turns_used"].append(turns_used)
            reward_extra_info["sem_gold_hit"].append(1.0 if sem_surfaced else 0.0)
            reward_extra_info["kw_gold_hit"].append(1.0 if kw_surfaced else 0.0)
            reward_extra_info["both_gold_hit"].append(1.0 if both_hit else 0.0)
            reward_extra_info["total_reward"].append(total)
            reward_extra_info["n_read_chunk_titles"].append(len(retrieved_titles))
            if r_a > 0.5:
                reward_extra_info["correct_response_length"].append(valid_response_len)
            else:
                reward_extra_info["wrong_response_length"].append(valid_response_len)

            if self._traj_log_path:
                traj_entries.append({
                    "step":              current_step,
                    "question":          question_str,
                    "tool_calls":        self._summarise_tool_calls(tool_interact_info),
                    "answer":            answer,
                    "target":            target_answers if isinstance(target_answers, list) else [target_answers],
                    "gt_titles":         list(supporting_titles),
                    "retrieved_titles":  list(retrieved_titles),
                    "sem_gold_surfaced": list(sem_surfaced),
                    "kw_gold_surfaced":  list(kw_surfaced),
                    "both_gold_hit":     bool(both_hit),
                    "turns_used":        int(turns_used),
                    "r_a":               round(float(r_a), 4),
                    "r_e":               round(float(r_e), 4),
                    "r_t":               round(float(r_t), 4),
                    "r_eff":             round(float(r_eff), 4),
                    "total":             round(float(total), 4),
                    "response_snippet":  response_str[:2000],
                })

            data_source = item.non_tensor_batch.get("data_source", "unknown")
            already_printed.setdefault(data_source, 0)
            if already_printed[data_source] < self.num_examine:
                already_printed[data_source] += 1
                print("=== GRASP Hybrid+Eff Reward ===")
                print(f"  data_source       : {data_source}")
                print(f"  answer            : {answer}")
                print(f"  target            : {target_answers}")
                print(f"  R_A (F1)          : {r_a:.3f}")
                print(f"  gt_titles         : {gt_titles}")
                print(f"  retrieved         : {retrieved_titles}")
                print(f"  R_E (F1, w={W_R_E}): {r_e:.3f}  contrib={W_R_E*r_e:.3f}")
                print(f"  sem_gold_surfaced : {sem_surfaced}")
                print(f"  kw_gold_surfaced  : {kw_surfaced}")
                print(f"  both_hit          : {both_hit}")
                print(f"  R_T (hybrid)      : {r_t:.3f}")
                print(f"  turns_used        : {turns_used}/{MAX_TURNS}")
                print(f"  R_eff (gated r_a>{RA_GATE}) : {r_eff:.3f}")
                print(f"  R_total           : {total:.3f}")
                print("=" * 40)

        if traj_entries:
            totals    = [e["total"] for e in traj_entries]
            best_idx  = int(np.argmax(totals))
            worst_idx = int(np.argmin(totals))
            rand_idx  = random.randrange(len(traj_entries))
            to_log = {best_idx, worst_idx, rand_idx}
            self._write_traj_log([traj_entries[k] for k in sorted(to_log)])

        for key in ("correct_response_length", "wrong_response_length"):
            vals = reward_extra_info[key]
            reward_extra_info[key] = [float(np.mean(vals)) if vals else 0.0] * len(reward_tensor)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": dict(reward_extra_info)}
        return reward_tensor
