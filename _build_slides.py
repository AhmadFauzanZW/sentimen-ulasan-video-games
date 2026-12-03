from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE

NAVY = RGBColor(0x1B, 0x26, 0x3B)
BLUE = RGBColor(0x2F, 0x5B, 0xEA)
LIGHT = RGBColor(0xEE, 0xF2, 0xFC)
GRAY = RGBColor(0x5B, 0x64, 0x75)
LINE = RGBColor(0xD5, 0xDA, 0xE3)
MUTED = RGBColor(0xB8, 0xC0, 0xD0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xC2, 0x41, 0x3B)
FONT = "Calibri"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def box(sl, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = sl.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(0.75)
    s.shadow.inherit = False
    return s


def text(sl, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, margin=0.0):
    """paras: list of paragraphs; paragraph = list of (text, size, bold, color) runs
    or dict(runs=[...], align=..., space=pt)."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    first = True
    for p in paras:
        opts = {}
        if isinstance(p, dict):
            opts = p
            runs = p["runs"]
        else:
            runs = p
        para = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        para.alignment = opts.get("align", PP_ALIGN.LEFT)
        para.space_after = Pt(opts.get("space", 0))
        para.line_spacing = opts.get("ls", 1.05)
        for (t, size, bold, color) in runs:
            r = para.add_run()
            r.text = t
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = color
    return tb


def header(sl, n, kicker, title):
    box(sl, 0, 0, 13.333, 0.12, fill=BLUE)
    text(sl, 0.6, 0.35, 9, 0.3, [[(kicker.upper(), 12, True, BLUE)]])
    text(sl, 0.6, 0.65, 12.1, 1.0, [[(title, 26, True, NAVY)]])
    text(sl, 0.6, 7.05, 9, 0.3,
         [[("MLOps  |  Kasus B: Sentimen Ulasan Video Games  |  Ahmad Fauzan (24110500007)", 10, False, GRAY)]])
    text(sl, 12.0, 7.05, 0.75, 0.3, [{"runs": [(f"{n}/3", 10, False, GRAY)], "align": PP_ALIGN.RIGHT}])


def notes(sl, t):
    sl.notes_slide.notes_text_frame.text = t


# ---------------------------------------------------------------- slide 1
s = prs.slides.add_slide(BLANK)
header(s, 1, "Proses pembangunan model",
       "Data dibagi menurut waktu, lalu diolah dengan TF-IDF dan Logistic Regression")

steps = [
    ("1", "Data",
     "File mentah berisi 4,6 juta ulasan Amazon. Saya baca per baris dan saya saring sampai 31 Desember 2019, "
     "rating 3 dibuang, rating 1-2 menjadi negatif dan rating 4-5 menjadi positif."),
    ("2", "Pembersihan",
     "Sebanyak 35.824 duplikat dibuang. Judul template seperti Five Stars dikosongkan karena langsung "
     "menyebut rating, sehingga model bisa menyontek tanpa membaca teksnya."),
    ("3", "Representasi teks",
     "TF-IDF unigram dan bigram dengan 400 ribu fitur. Bigram saya pilih supaya negasi seperti "
     "not worth dan not bad tetap terbaca."),
    ("4", "Model",
     "Logistic Regression dengan class_weight balanced dan C=8, dilatih di GPU dengan L-BFGS, "
     "lalu dikonversi ke sklearn supaya inference cukup di CPU."),
]
y = 1.85
for num, ttl, body in steps:
    box(s, 0.6, y, 6.6, 1.1, fill=LIGHT)
    c = box(s, 0.6, y, 0.08, 1.1, fill=BLUE)
    text(s, 0.85, y + 0.08, 0.5, 0.5, [[(num, 22, True, BLUE)]])
    text(s, 1.35, y + 0.07, 5.7, 0.3, [[(ttl, 14, True, NAVY)]])
    text(s, 1.35, y + 0.36, 5.7, 0.75, [[(body, 12, False, GRAY)]])
    y += 1.22

# right: temporal split
text(s, 7.7, 1.85, 5.0, 0.3, [[("Pembagian data berdasarkan waktu", 16, True, NAVY)]])
total_w = 5.0
parts = [("Train", "s.d. 2017", "2.010.818", 2.010818, NAVY),
         ("Tuning", "2018", "350.311", 0.350311, BLUE),
         ("Validasi", "2019", "416.844", 0.416844, RED)]
tot = sum(p[3] for p in parts)
x = 7.7
for name, per, n, val, col in parts:
    w = max(total_w * val / tot, 0.0)
    box(s, x, 2.35, w - 0.04, 0.55, fill=col)
    x += w
ky = 3.0
for (name, per, n, val, col) in parts:
    box(s, 7.7, ky + 0.06, 0.16, 0.16, fill=col)
    text(s, 7.98, ky, 4.7, 0.3, [[(f"{name} ({per}): ", 12, True, NAVY), (f"{n} ulasan", 12, False, GRAY)]])
    ky += 0.3

text(s, 7.7, 4.15, 5.0, 2.8, [
    {"runs": [("Saya tidak memakai random split karena model ini akan menilai ulasan yang datang setelah data "
               "latihnya. Dengan split waktu, kondisi produksi tersimulasi dengan jujur, sedangkan random split "
               "justru mencampur ulasan 2019 ke data latih.", 13, False, NAVY)], "space": 8},
    {"runs": [("Data 2018 saya pakai untuk memilih model, nilai C, dan threshold, sehingga data 2019 tidak pernah "
               "terlihat sebelum evaluasi akhir. Setelah semuanya ditetapkan, model dilatih ulang dengan data "
               "sampai 2018 (2.361.129 baris) dan dinilai satu kali di 2019.", 13, False, NAVY)], "space": 0},
])
notes(s, "Alur pembangunannya saya bagi menjadi empat langkah, yaitu data, pembersihan, representasi teks, dan model. "
         "Hal yang paling saya tekankan ada di pembersihan dan pembagian data. Judul template seperti Five Stars "
         "membocorkan rating dan muncul di 21 sampai 43 persen ulasan tahun 2014 sampai 2018, padahal di 2019 hanya "
         "0,03 persen. Karena itu judulnya saya kosongkan. Untuk pembagian data, saya pakai split berdasarkan waktu "
         "karena model nantinya menilai ulasan baru, dan data 2019 hanya dipakai satu kali di akhir.")

# ---------------------------------------------------------------- slide 2
s = prs.slides.add_slide(BLANK)
header(s, 2, "Pemilihan metode",
       "Logistic Regression unggul di kelas negatif dan tidak bergantung pada judul template")

text(s, 0.6, 1.8, 6.4, 0.6, [
    [("Macro-F1 di data tuning 2018", 14, True, NAVY)],
    [("Subset ulasan tanpa judul template, supaya perbandingannya adil", 11, False, GRAY)]])

cd = CategoryChartData()
cats = ["Dummy (selalu positif)", "Complement Naive Bayes", "LogReg, judul template dipakai",
        "LogReg, judul template dikosongkan"]
vals = [0.4374, 0.8980, 0.9409, 0.9418]
cd.categories = cats
cd.add_series("Macro-F1", vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(2.45), Inches(6.5), Inches(3.2), cd)
ch = gf.chart
ch.has_legend = False
ch.has_title = False
ch.font.name = FONT
ch.font.size = Pt(12)
ch.font.color.rgb = NAVY
cax = ch.category_axis
cax.reverse_order = True
cax.format.line.color.rgb = LINE
cax.has_major_gridlines = False
cax.tick_labels.font.size = Pt(12)
vax = ch.value_axis
vax.minimum_scale = 0
vax.maximum_scale = 1.1
vax.visible = False
vax.has_major_gridlines = False
plot = ch.plots[0]
plot.gap_width = 55
plot.vary_by_categories = False
ser = plot.series[0]
cols = [MUTED, MUTED, MUTED, BLUE]
labels = ["0,4374", "0,8980", "0,9409", "0,9418"]
for i in range(4):
    pt = ser.points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = cols[i]
    dl = pt.data_label
    dl.has_text_frame = True
    dl.text_frame.text = labels[i]
    r = dl.text_frame.paragraphs[0].runs[0]
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.name = FONT
    r.font.color.rgb = NAVY
    from pptx.enum.chart import XL_LABEL_POSITION
    dl.position = XL_LABEL_POSITION.OUTSIDE_END

text(s, 0.6, 5.8, 6.5, 1.2, [
    {"runs": [("Dummy mendapat accuracy 79,9% tetapi macro-F1 hanya 0,44, karena kelas positif mencapai 82,4% dan "
               "F1 negatifnya nol. Itu sebabnya saya memakai macro-F1 sebagai metrik utama, bukan accuracy.",
               12, False, NAVY)]}])

# right column: three decisions
def card(sl, x, y, w, h, ttl, body_runs):
    box(sl, x, y, w, h, fill=LIGHT)
    box(sl, x, y, 0.08, h, fill=BLUE)
    text(sl, x + 0.25, y + 0.08, w - 0.4, 0.3, [[(ttl, 14, True, NAVY)]])
    text(sl, x + 0.25, y + 0.4, w - 0.4, h - 0.45, [body_runs])


card(s, 7.5, 1.85, 5.25, 1.55, "Kenapa bukan Naive Bayes",
     [("Naive Bayes menganggap tiap kata berdiri sendiri, sedangkan Logistic Regression mempelajari bobot semua "
       "n-gram sekaligus. Selisih terbesarnya ada di F1 negatif, yaitu 0,9111 berbanding 0,8475.",
       12, False, GRAY)])
card(s, 7.5, 3.55, 5.25, 1.55, "Kenapa judul template dikosongkan",
     [("Di seluruh data 2018, model yang memakai judul template terlihat lebih baik (0,9493 berbanding 0,9406). "
       "Namun di subset tanpa judul template keunggulannya hilang (0,9409 berbanding 0,9418), jadi skornya semu.",
       12, False, GRAY)])
card(s, 7.5, 5.25, 5.25, 1.6, "Tuning C dan threshold",
     [("C=8 memberi skor tuning tertinggi (0,9410) dengan gap train dan tuning yang masih wajar (0,0347). "
       "Threshold 0,34 saya pilih karena class_weight balanced menggeser probabilitas, dan macro-F1 tuning "
       "naik dari 0,9442 menjadi 0,9490.", 12, False, GRAY)])
notes(s, "Saya mulai dari model paling sederhana lalu naik bertahap supaya setiap kenaikan skor punya pembanding. "
         "Dummy menunjukkan kenapa accuracy menyesatkan, Complement Naive Bayes menjadi baseline klasik untuk teks, "
         "dan Logistic Regression menjadi kandidat utama. Satu model pembanding sengaja saya latih dengan judul "
         "template untuk membuktikan bahwa keunggulan skornya hanya datang dari judul yang membocorkan rating. "
         "Nilai C dan threshold dipilih di data 2018, bukan di data validasi.")

# ---------------------------------------------------------------- slide 3
s = prs.slides.add_slide(BLANK)
header(s, 3, "Hasil evaluasi",
       "Macro-F1 validasi 2019 mencapai 0,9489 dan stabil sepanjang tahun")

metrics = [("0,9489", "Macro-F1"), ("0,9161", "F1 negatif"), ("0,9817", "F1 positif"),
           ("93,5%", "Recall negatif"), ("0,8981", "Precision negatif"), ("97,0%", "Accuracy")]
cw, gap = 1.9, 0.14
x = 0.6
for i, (v, l) in enumerate(metrics):
    fill = BLUE if i == 0 else LIGHT
    vc = WHITE if i == 0 else NAVY
    lc = WHITE if i == 0 else GRAY
    box(s, x, 1.85, cw, 1.2, fill=fill)
    text(s, x, 1.97, cw, 0.6, [{"runs": [(v, 28, True, vc)], "align": PP_ALIGN.CENTER}])
    text(s, x, 2.6, cw, 0.35, [{"runs": [(l, 12, False, lc)], "align": PP_ALIGN.CENTER}])
    x += cw + gap

# comparison table
text(s, 0.6, 3.35, 5.6, 0.3, [[("Macro-F1 di data validasi 2019", 14, True, NAVY)]])
rows = [("Model", "Macro-F1"),
        ("Dummy (selalu positif)", "0,4519"),
        ("Logistic Regression, threshold 0,5", "0,9433"),
        ("Logistic Regression, threshold 0,34 (final)", "0,9489")]
tbl_shape = s.shapes.add_table(len(rows), 2, Inches(0.6), Inches(3.75), Inches(5.6), Inches(1.7))
tbl = tbl_shape.table
tbl.columns[0].width = Inches(4.0)
tbl.columns[1].width = Inches(1.6)
tblPr = tbl_shape._element.graphic.graphicData.tbl.tblPr
tblPr.set("bandRow", "0")
tblPr.set("firstRow", "0")
for r, (a, b) in enumerate(rows):
    tbl.rows[r].height = Inches(0.42)
    for c, val in enumerate((a, b)):
        cell = tbl.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY if r == 0 else (LIGHT if r == 3 else WHITE)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.12)
        cell.margin_right = Inches(0.12)
        tf = cell.text_frame
        tf.text = val
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if c == 1 else PP_ALIGN.LEFT
        f = p.runs[0].font
        f.name = FONT
        f.size = Pt(12)
        f.bold = (r == 0 or r == 3)
        f.color.rgb = WHITE if r == 0 else NAVY

text(s, 0.6, 5.65, 5.6, 1.3, [
    {"runs": [("Skor validasi sejalan dengan skor tuning 2018 (0,9490), artinya threshold yang dipilih di 2018 "
               "tetap bekerja di tahun berikutnya. Selisih dengan skor train (0,9734) sekitar 0,0245, yang "
               "menandakan overfitting ringan.", 12, False, NAVY)]}])

# right: reading of the results
text(s, 6.7, 3.35, 6.0, 0.3, [[("Cara membaca hasilnya", 14, True, NAVY)]])
items = [
    ("Stabil per bulan. ",
     "Macro-F1 bulanan 2019 ada di 0,9452 sampai 0,9530 dengan standar deviasi 0,0023, walaupun proporsi "
     "ulasan negatif bergerak dari 15,7% sampai 19,4%. Rentang ini saya jadikan acuan awal monitoring."),
    ("Keluhan jarang terlewat. ",
     "Sebanyak 93,5% ulasan negatif berhasil dikenali, dan hanya 2,3% ulasan positif yang salah ditandai "
     "negatif. Dari 10 ulasan yang ditandai negatif, sekitar 9 memang negatif."),
    ("Lemah di ulasan panjang. ",
     "Macro-F1 turun menjadi 0,9085 pada ulasan di atas 300 kata karena pujian dan keluhan bercampur. "
     "Dampaknya kecil karena kelompok ini hanya 1,1% dari data validasi."),
]
yy = 3.75
for lead, body in items:
    box(s, 6.7, yy, 0.06, 0.98, fill=BLUE)
    text(s, 6.95, yy - 0.02, 5.8, 1.05, [[(lead, 12, True, NAVY), (body, 12, False, GRAY)]])
    yy += 1.07
notes(s, "Model final dilatih ulang dengan data sampai 2018 lalu dinilai satu kali di 2019, dan hasilnya macro-F1 "
         "0,9489. Angka ini jauh di atas Dummy dan sejalan dengan skor tuning, sehingga threshold 0,34 terbukti tidak "
         "hanya cocok untuk data tuning. Dari sisi bisnis, 93,5 persen keluhan berhasil dikenali dengan beban baca "
         "ulasan salah tandai yang kecil. Kelemahan model ada di ulasan yang panjang, tetapi jumlahnya hanya sekitar "
         "1,1 persen. Rentang macro-F1 bulanan akan saya pakai sebagai acuan monitoring di pertemuan berikutnya.")

out = "Presentasi_Model_Sentimen_Video_Games.pptx"
prs.save(out)
print("saved", out)
