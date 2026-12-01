"""On-Policy Codec Distillation for Efficient All-in-One Video Generation (CodecOPSD).

Authors: Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng

Copyright (c) 2026 The CodecOPSD Authors. All rights reserved.

What the page shows of a request: the Student / Teacher results with their labels, the core line (condition tokens,
denoising time, speed-up; precomputed results marked), the reference views, the stage table folded under them and the
setting (`outputs_of`), as Gradio updates (`ui_outputs`), and the outputs after Stop (`stopped`).
"""

import html
import re

import gradio as gr
import torch

from . import state
from .media import fast_result
from .state import NAME, SAMPLER, SHORT, budget_gib
from .stats import stats_html
from .views import drop_note, refs_html


def short_gpu(name):
    """A GPU's name as the page shows it: "RTX PRO 6000 Blackwell" for "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    also as the ZeroGPU MIG instance of the whole card ("... MIG 4g.96gb", every slice: fountain_serenade Ours denoise
    29.2 s there vs 28.7 s stored from our card), so a live run and a stored one are compared."""
    for cut in ("NVIDIA ", " Server Edition", " Workstation Edition", " Max-Q Workstation Edition", " MIG 4g.96gb"):
        name = name.replace(cut, "")
    return name.strip()


def outputs_of(runs, order, refs=None, extra=(), stored=(), model=None, setting=None, elsewhere=()):
    """The outputs so far. `runs`: every result on the page (this request's, earlier ones of this page with the same
    inputs, and results computed in advance: `stored`); `order`: the models this request runs, the ones still to run
    marked running / next; `elsewhere`: models another request of this page is running on the same inputs. The labels
    name the models; under the results: the tokens the Student drops and the speed-up of the denoising (the
    transformer's steps, the part CodecOPSD speeds up), Original values in black, Ours values in blue; then the
    reference views, the stage table (folded) and the setting. `refs`: the reference views of the Student (default:
    those of the Student in `runs`)."""
    pending = [w for w in order if w not in runs]
    oom = {w for w, r in runs.items() if r.get("oom")}
    # the extreme page: a refusal's reason or the stage that ran out of memory (inference/extreme/demo.py `failure`)
    why = {w: runs[w] for w in oom if runs[w].get("reason")} if state.EXTREME is not None else {}
    runs = {w: r for w, r in runs.items() if w not in oom}
    labels = {}
    for w in ("student", "released"):
        if w in oom and w in why and why[w].get("too_large"):
            labels[w] = f"{NAME[w]} · too large for the {budget_gib():g} GB budget"
        elif w in oom:
            labels[w] = f"{NAME[w]} · out of GPU memory within the {budget_gib():g} GB budget"
        elif w in runs:
            size = runs[w].get("size")  # a picture's output size (`requests`, `cache.stored_run`): it changes per request
            labels[w] = (NAME[w] + (" · precomputed" if w in stored else "")
                         + (f" · output {size[0]} x {size[1]}" if size else ""))
        elif w in pending:
            labels[w] = NAME[w] + (" · running" if w == pending[0] else " · next")
        elif w in elsewhere:
            labels[w] = NAME[w] + " · running"
        else:
            labels[w] = NAME[w] + (" · not run for these inputs" if runs or pending else "")
    here = torch.cuda.get_device_name() if torch.cuda.is_available() else "this GPU"
    gpus = {w: short_gpu(r.get("gpu") or here) for w, r in runs.items()}  # where each time was measured
    compare = len(set(gpus.values())) <= 1
    s, t = runs.get("student"), runs.get("released")
    gpu = lambda w: gpus[w]
    if refs is None:
        refs = (s or {}).get("refs") or []
    counted = [r for r in refs if r.get("total")]
    color = lambda w, text: f'<span class="v-{w}">{text}</span>'  # Original values black, Ours values blue
    parts = []  # ONE core line: condition tokens, then the denoising time (the part CodecOPSD speeds up)
    if s and counted:
        total, kept = sum(r["total"] for r in counted), sum(r["kept"] for r in counted)
        parts.append(f"Tokens {color('released', thousands(total))} → {color('student', thousands(kept))} "
                     f"{drop_note(total, kept)}")
    elif s and s.get("drop"):
        parts.append(f"Tokens {color('student', format(s['drop'], '.0%'))} dropped")
    if s and t and compare:
        od, td = round(s["denoise"], 1), round(t["denoise"], 1)
        parts.append(f"Denoising {color('released', f'{td:.1f} s')} → {color('student', f'{od:.1f} s')} · "
                     f'<span class="speedup">{td / od:.1f}x faster</span> ({gpu("student")})')
    elif s and not t and s.get("teacher_denoise"):  # a precomputed result that comes with its Teacher's time only
        od, td = round(s["denoise"], 1), round(s["teacher_denoise"], 1)
        parts.append(f"Denoising {color('released', f'{td:.1f} s')} → {color('student', f'{od:.1f} s')} · "
                     f'<span class="speedup">{td / od:.1f}x faster</span> ({gpu("student")})')
    elif t and not s and ("student" in pending or "student" in elsewhere) and expected_student(t, setting):
        td = round(t["denoise"], 1)  # Ours still running: its expected time next to the Original's measured one
        parts.append(f"Denoising {color('released', f'{td:.1f} s')} → "
                     f"{color('student', f'≈{expected_student(t, setting):.0f} s')} expected ({gpu('released')})")
    else:
        parts += [f"Denoising ({SHORT[w]}) {color(w, format(runs[w]['denoise'], '.1f') + ' s')} ({gpu(w)})"
                  for w in ("student", "released") if w in runs]
    if oom:
        parts += [f"{SHORT[w]}: " + (html.escape(why[w]["reason"], quote=False) if w in why else
                                      f"out of GPU memory within the {budget_gib():g} GB budget") for w in sorted(oom)]
    lines = [f'<span class="core">{part}</span>' for part in parts]  # one short line each
    shown_stored = [w for w in ("student", "released") if w in stored and w in runs]
    if shown_stored:  # results computed in advance for a bundled example
        lines.insert(0, '<span class="precomputed">Precomputed</span> '
                        '<span class="precomputed-note">· Generate runs it again</span>')
    # the setting, at the bottom of the page in small type
    base, ours_setting = setting if isinstance(setting, tuple) else (setting, None)
    foot = [SAMPLER[model]] if model in SAMPLER else []
    foot += [base] if base else []
    if ours_setting and s:
        foot.append(ours_setting)
    if s and t and not compare:
        foot.append("the two times were measured on different GPUs")
    if budget_gib():
        plan = getattr(state.ARGS, "plan", None)
        foot.append(f"GPU memory budget {budget_gib():g} GB" + (f" ({plan['text']})" if plan else ""))
    note = ("Setting: " + "; ".join(foot) + ".") if foot else ""
    done = list(lines)
    if pending:
        lines.append(f"Running {NAME[pending[0]]} ...")
    return dict(student=fast_result((s or {}).get("result")), released=fast_result((t or {}).get("result")), refs=refs,
                setting=note, stats=stats_html(runs, stored),
                info="  \n".join([*lines, *extra]), labels=labels, done="  \n".join(done))


def expected_student(t, setting):
    """Ours' expected denoising seconds from the Original's measured run of the same request: the Original's tokens per
    step (its clock row "denoise (N tokens per step)") minus the output's (from the setting's "output H x W, F
    frames"), of which Ours keeps about 40 % (codec pruning on the page's examples: 30-45 % of the reference and VLM
    rows), and the time scaled with a * T + b * T^2 (the per-step fit of the Space's stack). None when unknown."""
    rows = [r["stage"] for r in getattr(t.get("clock"), "rows", [])] or [k for k, _ in t.get("stats", [])]
    m = next((re.search(r"denoise \(([0-9,]+) tokens per step\)", r) for r in rows if r.startswith("denoise (")), None)
    base = setting[0] if isinstance(setting, tuple) else setting
    o = re.search(r"output (\d+) x (\d+), (\d+) frames", base or "")
    if not (m and o and t.get("denoise")):
        return None
    total = int(m.group(1).replace(",", ""))
    h, w, f = map(int, o.groups())
    out = (1 if f <= 1 else max(f - 5, 0) // 17 * 5 + 2) * (h // 32) * (w // 32)
    ours = out + 0.4 * max(total - out, 0)
    cost = lambda n: 1.0e-4 * n + 2.0e-9 * n * n
    return t["denoise"] * cost(ours) / cost(total)


def thousands(n):
    """A token count in thousands: 40184 -> "40.2k"."""
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def page_outputs(r):
    """The outputs of one yield of a request; a refused request leaves the outputs as they are and says why."""
    if "refused" in r:
        text = html.escape(r["refused"], quote=False)  # the warning and the Markdown read <Picture 1> as a tag otherwise
        gr.Warning(text)
        return gr.update(), gr.update(), gr.update(), f"**Not run**: {text}", gr.update()
    return (*ui_outputs(r), shown(r))


def shown(r):
    """What the Stop button needs of the outputs on the page: their labels and the finished lines of the info."""
    return {"labels": r.get("labels", {}), "done": r.get("done", "")}


def ui_outputs(r):
    """Gradio updates of (Student, Teacher, reference views + stage table + setting, core line). Both results are on
    the page (the carousel's two pages, or side by side)."""
    labels = r.get("labels", {})
    return (gr.update(value=r.get("student"), label=labels.get("student", NAME["student"])),
            gr.update(value=r.get("released"), label=labels.get("released", NAME["released"])),
            refs_html(r.get("refs"), r.get("setting")) + r.get("stats", ""),
            r.get("info") or "")


def stopped(last):
    """Stop: the outputs still marked running / next say stopped (the finished ones stay)."""
    if not last or not any("running" in l or "· next" in l for l in last["labels"].values()):
        return gr.update(), gr.update(), gr.update(), last
    halted = {w for w, l in last["labels"].items() if "running" in l or "· next" in l}
    labels = {w: (f"{NAME[w]} · stopped" if w in halted else l) for w, l in last["labels"].items()}
    done = "  \n".join(filter(None, [last["done"], "Stopped."]))
    return (*(gr.update(label=labels[w]) if w in labels else gr.update() for w in ("student", "released")), done,
            {**last, "labels": labels, "done": done})
