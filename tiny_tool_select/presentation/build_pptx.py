"""Build the presentation as a .pptx from the experiment results.

All numbers are read from results/*.json and runs/ft1/train_log.json, so the slides match the run.

Setup (once):   pip install python-pptx
Run:            python build_pptx.py
Output:         ai_tool_selection.pptx (in this folder)
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "ai_tool_selection.pptx"

# Colorblind-safe palette: blue (fine-tuned), gray (original), orange (rule-based).
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x6B, 0x72, 0x80)
FT = RGBColor(0x1F, 0x5F, 0xA8)
BASE = RGBColor(0x8A, 0x8F, 0x98)
RULE = RGBColor(0xD9, 0x77, 0x06)
TINT = RGBColor(0xEE, 0xF4, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"


def load(name):
    with open(ROOT / "results" / name, encoding="utf-8") as f:
        return json.load(f)


rule = load("rule_test_summary.json")
base = load("base_test_summary.json")
ft = load("ft1_test_summary.json")
bench_base = load("benchmark_base.json")
bench_ft = load("benchmark_ft1.json")
with open(ROOT / "runs" / "ft1" / "train_log.json", encoding="utf-8") as f:
    train = json.load(f)

def pct(x):
    return f"{x:.1f}%"


train_minutes = train["train_seconds"] / 60
steps = train["train_loss"][-1]["step"]
loss_first = train["train_loss"][0]["loss"]
loss_last = train["train_loss"][-1]["loss"]
epochs = train["args"]["epochs"]
lr = train["args"]["lr"]
grad_accum = train["args"]["grad_accum"]
micro_bs = train["args"]["micro_bs"]
lora_r = train["args"]["lora_r"]

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
TOTAL = 9  # numbered content slides (title slide is not numbered)


def text(slide, x, y, w, h, lines, size=20, bold=False, color=INK, align=None, anchor=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    if anchor is not None:
        tf.vertical_anchor = anchor
    for i, line in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = FONT
        p.space_after = Pt(10)
        if align is not None:
            p.alignment = align
    return box


def bullets(slide, items, y=1.9, size=24, x=0.8, w=11.7, h=4.6):
    return text(slide, x, y, w, h, ["•  " + item for item in items], size=size)


def chrome(slide, kicker, title, n=None):
    text(slide, 0.8, 0.45, 11.7, 0.4, kicker.upper(), size=14, bold=True, color=FT)
    text(slide, 0.8, 0.8, 11.7, 0.9, title, size=32, bold=True)
    if n is not None:
        text(slide, 0.8, 6.9, 11.7, 0.4, f"{n} / {TOTAL}", size=12, color=MUTED, align=PP_ALIGN.RIGHT)


def takeaway(slide, x, y, w, h, head, body):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = TINT
    shape.line.fill.background()
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.3)
    p = tf.paragraphs[0]
    r1 = p.add_run()
    r1.text = head + "  "
    r1.font.bold = True
    r1.font.size = Pt(20)
    r1.font.color.rgb = FT
    r1.font.name = FONT
    r2 = p.add_run()
    r2.text = body
    r2.font.size = Pt(20)
    r2.font.color.rgb = INK
    r2.font.name = FONT


def table(slide, rows, x, y, w, col_widths, size=18, row_h=0.5):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                                   Inches(w), Inches(row_h * len(rows)))
    tbl = shape.table
    for c, cw in enumerate(col_widths):
        tbl.columns[c].width = Inches(cw)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = str(value)
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
            run = para.runs[0]
            run.font.size = Pt(size)
            run.font.name = FONT
            run.font.bold = (r == 0) or (c == 3)
            run.font.color.rgb = MUTED if r == 0 else (FT if c == 3 else INK)
    return shape


def bar_chart(slide, x, y, w, h, categories, values, colors, fmt='0.0"%"'):
    data = CategoryChartData()
    data.categories = categories
    data.add_series("Value", values)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y),
                                   Inches(w), Inches(h), data).chart
    chart.has_legend = False
    chart.font.size = Pt(18)
    chart.font.name = FONT
    chart.value_axis.minimum_scale = 0
    chart.value_axis.maximum_scale = 100
    chart.value_axis.has_major_gridlines = False
    chart.value_axis.tick_labels.font.size = Pt(14)
    plot = chart.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.number_format = fmt
    labels.number_format_is_linked = False
    labels.position = XL_LABEL_POSITION.OUTSIDE_END
    labels.font.size = Pt(18)
    labels.font.bold = True
    series = plot.series[0]
    for i, color in enumerate(colors):
        point = series.points[i]
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = color
    return chart


# 1. Title -------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
text(s, 0.8, 2.2, 11.7, 0.4, "AI SYSTEMS PROJECT", size=16, bold=True, color=FT)
text(s, 0.8, 2.7, 11.7, 1.6, "Tiny Models for Fast and Accurate API Tool Selection", size=44, bold=True)
text(s, 0.8, 4.5, 11.7, 1.0,
     "Can a 0.8B model, LoRA fine-tuned on one narrow task, match a rule-based system "
     "and a general model on tool calls?", size=22, color=MUTED)

# 2. Motivation --------------------------------------------------------
s = prs.slides.add_slide(BLANK)
chrome(s, "Motivation", "Why a small model for tool calls?", 1)
bullets(s, [
    "AI agents call tools many times per task",
    "Each decision has a small, structured output: a tool name and JSON arguments",
    "Large models are costly and slow for this repetitive step",
    "Question: can a small, specialized model be accurate enough and cheaper to serve?",
])

# 3. Task and dataset --------------------------------------------------
s = prs.slides.add_slide(BLANK)
chrome(s, "Methodology", "Task and dataset", 2)
bullets(s, [
    "10 simulated tools (create_event, send_message, search_file, ...)",
    'Request in, JSON call out: {"tool": "create_reminder", "arguments": {...}}',
    "Templated requests with varied wording, dates, times, and missing fields",
    "Test set: half seen phrasings, half phrasings never used in training",
], w=7.2, h=4.0)
for i, (num, lbl) in enumerate([("8,000", "train"), ("1,000", "validation"), ("1,000", "test")]):
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.4), Inches(1.9 + i * 1.5),
                             Inches(3.9), Inches(1.25))
    box.fill.solid()
    box.fill.fore_color.rgb = TINT
    box.line.fill.background()
    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = num
    r.font.size = Pt(36)
    r.font.bold = True
    r.font.color.rgb = FT
    r.font.name = FONT
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = lbl
    r2.font.size = Pt(16)
    r2.font.color.rgb = MUTED
    r2.font.name = FONT

# 4. Pipeline ----------------------------------------------------------
s = prs.slides.add_slide(BLANK)
chrome(s, "Methodology", "System pipeline", 3)
steps_list = ["Natural-language request", "Qwen3.5-0.8B + LoRA", "JSON call",
              "Schema validator", "Simulated API"]
for i, label in enumerate(steps_list):
    x = 0.8 + i * 2.36
    shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.3),
                               Inches(2.0), Inches(1.3))
    shape.fill.solid()
    shape.fill.fore_color.rgb = WHITE if i < 4 else TINT
    shape.line.color.rgb = FT if i < 4 else MUTED
    shape.line.width = Pt(2)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size = Pt(16)
    r.font.color.rgb = INK
    r.font.name = FONT
    if i < 4:
        text(s, x + 2.0, 2.6, 0.36, 0.6, "→", size=26, color=MUTED, align=PP_ALIGN.CENTER)
bullets(s, [
    "Metrics: JSON validity, tool accuracy, argument accuracy, complete-call accuracy, execution",
    "Execution correct: the call leaves the simulated API in the same state as the gold call",
], y=4.2, size=22)

# 5. Training ----------------------------------------------------------
s = prs.slides.add_slide(BLANK)
chrome(s, "Methodology", "LoRA fine-tuning", 4)
bullets(s, [
    f"Base: Qwen3.5-0.8B, LoRA rank {lora_r}, all linear layers",
    "Loss computed on the JSON output only",
    f"{epochs} epoch, learning rate {lr:g}, effective batch {micro_bs * grad_accum}",
    f"{steps} optimizer steps, about {train_minutes:.0f} minutes on one RTX 4000 Ada",
    f"Training loss fell from {loss_first:.3f} (first log) to {loss_last:.5f} (final)",
])

# 6. Results: call accuracy -------------------------------------------
s = prs.slides.add_slide(BLANK)
chrome(s, "Results", "Complete-call accuracy on the test set", 5)
bar_chart(s, 0.8, 1.9, 11.7, 4.3,
          ["Original model (no tuning)", "Rule-based", "Fine-tuned (ours)"],
          [base["call_acc"], rule["call_acc"], ft["call_acc"]],
          [BASE, RULE, FT])
text(s, 0.8, 6.3, 11.7, 0.5,
     f"Tool choice alone: fine-tuned {pct(ft['tool_acc'])}, rule-based {pct(rule['tool_acc'])}, "
     f"original {pct(base['tool_acc'])}", size=16, color=MUTED)

# 7. Results: execution and generalization ----------------------------
s = prs.slides.add_slide(BLANK)
chrome(s, "Results", "Execution and generalization", 6)
rows = [
    ["Test set (n = 1,000)", "Original", "Rule-based", "Fine-tuned"],
    ["JSON valid", pct(base["json_valid"]), pct(rule["json_valid"]), pct(ft["json_valid"])],
    ["Schema valid", pct(base["schema_valid"]), pct(rule["schema_valid"]), pct(ft["schema_valid"])],
    ["Argument accuracy", pct(base["arg_acc"]), pct(rule["arg_acc"]), pct(ft["arg_acc"])],
    ["Execution correct", pct(base["exec_acc"]), pct(rule["exec_acc"]), pct(ft["exec_acc"])],
    ["Call accuracy, seen phrasings", pct(base["by_unseen_template"]["seen"]["call_acc"]),
     pct(rule["by_unseen_template"]["seen"]["call_acc"]), pct(ft["by_unseen_template"]["seen"]["call_acc"])],
    ["Call accuracy, unseen phrasings", pct(base["by_unseen_template"]["unseen"]["call_acc"]),
     pct(rule["by_unseen_template"]["unseen"]["call_acc"]), pct(ft["by_unseen_template"]["unseen"]["call_acc"])],
]
table(s, rows, 0.8, 1.9, 11.7, [4.9, 2.2, 2.2, 2.4], size=20, row_h=0.6)
text(s, 0.8, 6.3, 11.7, 0.5,
     f"Validation set: fine-tuned model scored {pct(load('ft1_val_summary.json')['call_acc'])} on complete-call accuracy.",
     size=16, color=MUTED)

# 8. Results: efficiency ----------------------------------------------
s = prs.slides.add_slide(BLANK)
chrome(s, "Results", "Efficiency on one RTX 4000 Ada", 7)
lb, lf = bench_base["latency_single_stream"], bench_ft["latency_single_stream"]
rows = [
    ["Metric (300 requests)", "Original", "Fine-tuned"],
    ["Median latency, batch 1", f"{lb['p50_ms']:,.0f} ms", f"{lf['p50_ms']:,.0f} ms"],
    ["Throughput, batch 4", f"{bench_base['throughput']['requests_per_s']:.2f} req/s",
     f"{bench_ft['throughput']['requests_per_s']:.2f} req/s"],
    ["Peak GPU memory, batch 1", f"{bench_base['peak_gpu_mem_single_mb']:,.0f} MB",
     f"{bench_ft['peak_gpu_mem_single_mb']:,.0f} MB"],
    ["Weights in memory", f"{bench_base['in_memory_weight_mb']:,.0f} MB",
     f"{bench_ft['in_memory_weight_mb']:,.0f} MB"],
    ["Adapter on disk", "–", f"{bench_ft['adapter_disk_mb']:.0f} MB"],
]
table(s, rows, 0.8, 1.9, 11.7, [5.7, 3.0, 3.0], size=20, row_h=0.6)
text(s, 0.8, 5.8, 11.7, 0.8,
     "The fine-tuned model is slower here, likely because the LoRA adapter is not merged into the "
     "base weights. Not yet verified.", size=16, color=MUTED)

# 9. Takeaways ---------------------------------------------------------
s = prs.slides.add_slide(BLANK)
chrome(s, "Takeaways", "What the results show", 8)
takeaway(s, 0.8, 1.9, 11.7, 0.95, "Specialization works:",
         f"{pct(base['call_acc'])} → {pct(ft['call_acc'])} complete-call accuracy with a 0.8B model.")
takeaway(s, 0.8, 3.0, 11.7, 0.95, "Rules are not enough:",
         f"the rule-based system picks the right tool {pct(rule['tool_acc'])} of the time, "
         f"but gets arguments right only {pct(rule['arg_acc'])} of the time.")
takeaway(s, 0.8, 4.1, 11.7, 0.95, "Generalization is the real test:",
         f"{pct(ft['by_unseen_template']['seen']['call_acc'])} on seen phrasings, "
         f"{pct(ft['by_unseen_template']['unseen']['call_acc'])} on unseen. "
         "Validation saturated, so it cannot separate methods.")
takeaway(s, 0.8, 5.2, 11.7, 0.95, "Efficiency is not yet shown:",
         "the fine-tuned model is slower here. The comparison with a larger model is out of scope.")

# 10. Limitations and next steps --------------------------------------
s = prs.slides.add_slide(BLANK)
chrome(s, "Limitations and next steps", "Limits of this run and what comes next", 9)
text(s, 0.8, 1.9, 5.6, 0.5, "Limitations", size=24, bold=True, color=FT)
bullets(s, [
    "Templated data, so the task may be easier than real requests",
    "Single run, single seed, one epoch",
    "Validation set saturated at 100%",
    "Efficiency numbers not yet like-for-like on output length",
], y=2.5, size=20, x=0.8, w=5.6, h=3.8)
text(s, 6.9, 1.9, 5.6, 0.5, "Next steps", size=24, bold=True, color=FT)
bullets(s, [
    "Merge the LoRA adapter for faster inference, then re-benchmark",
    f"Analyze the {100 - ft['by_unseen_template']['unseen']['call_acc']:.1f}% unseen-phrasing errors "
    "and add targeted examples",
    "Run the optional int8 and nf4 quantization experiment",
], y=2.5, size=20, x=6.9, w=5.6, h=3.8)

prs.save(OUT)
print(f"Saved {OUT}")
