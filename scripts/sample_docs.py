"""Generate the sample documents used by the tests and by the demo run.

Each sample has real text pages and one scanned page: the scanned page is a rendered
image with no text layer, so the OCR fallback is exercised for real instead of mocked.

Text pages are produced with fpdf2, which shapes Arabic correctly and writes a
ToUnicode map, so the extracted text comes back in logical order.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
from fpdf import FPDF

ARABIC_FONT = "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"
LATIN_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"

ARABIC_PAGES: list[str] = [
    """عقد إيجار شقة سكنية

الطرف الأول: المالك أحمد محمود السيد، المقيم في الإسكندرية.
الطرف الثاني: المستأجرة سارة عبد الرحمن، المقيمة في القاهرة.

البند الأول: يلتزم المالك بتسليم الشقة خالية من العيوب وبحالة صالحة للسكن في تاريخ أول ديسمبر.
البند الثاني: مدة الإيجار سنتان تبدأ من أول ديسمبر وتنتهي في آخر نوفمبر بعد عامين.
البند الثالث: الإيجار الشهري ثمانية آلاف وخمسمائة جنيه مصري يدفع في أول كل شهر.
البند الرابع: مبلغ التأمين سبعة عشر ألف جنيه يرد للمستأجرة عند انتهاء العقد بعد خصم أي تلفيات.
البند الخامس: يلتزم المستأجر بإخطار المالك كتابة قبل ستين يوما من رغبته في عدم التجديد.
""",
    """البند السادس: أعمال الصيانة الأساسية والترميمات الإنشائية على عاتق المالك.
البند السابع: لا يجوز للمستأجر تأجير الشقة من الباطن أو استخدامها في غير السكن.
البند الثامن: يتحمل المستأجر قيمة استهلاك الكهرباء والمياه والغاز.
البند التاسع: في حال تأخر سداد الإيجار عن خمسة عشر يوما يحق للمالك إنذار المستأجر كتابة.
البند العاشر: أي نزاع ينشأ عن هذا العقد تختص به محكمة الإسكندرية الاقتصادية.
""",
]

ARABIC_SCANNED_PAGE = """ملحق عقد الإيجار
اتفق الطرفان على أن يتحمل المالك مصاريف إصلاح المصعد بالكامل خلال الشهر الأول.
ويدفع المستأجر مبلغا إضافيا وقدره خمسمائة جنيه مقابل فرش الشقة.
حرر هذا الملحق في الإسكندرية بتاريخ الخامس عشر من نوفمبر.
"""

ENGLISH_PAGES: list[str] = [
    """Commercial Lease Agreement

Landlord: Northgate Properties LLC, registered in Alexandria.
Tenant: Delta Analytics Ltd, registered in Cairo.

Clause 1. The landlord shall deliver the premises in good repair on the commencement date.
Clause 2. The term of this lease is three years, commencing on 1 March and ending on 28 February.
Clause 3. The annual rent is 14,400 US dollars, payable in twelve monthly instalments of 1,200 dollars.
Clause 4. The tenant shall pay a security deposit of 2,400 US dollars, refundable within 30 days.
Clause 5. Either party may terminate this lease by giving sixty days written notice to the other party.
""",
    """Clause 6. Structural repairs and the replacement of the building systems are the landlord's responsibility.
Clause 7. The tenant may not sublet the premises without the landlord's prior written consent.
Clause 8. The tenant shall keep the premises insured against fire and public liability.
Clause 9. Late payment of rent for more than ten days entitles the landlord to charge interest.
Clause 10. This agreement is governed by the laws of Egypt and the courts of Alexandria.
""",
]

ENGLISH_SCANNED_PAGE = """Addendum to the lease
The landlord agrees to install a backup generator before the end of the first quarter.
The tenant agrees to pay an additional fit-out contribution of 3,500 dollars, payable
in two instalments, the first due on 15 April.
Signed at Alexandria on 15 November.
"""


def _page_pdf(text: str, font_path: str, rtl: bool) -> FPDF:
    pdf = FPDF(unit="pt", format="A4")
    pdf.add_font("body", "", font_path)
    pdf.set_font("body", size=12)
    pdf.set_text_shaping(True)
    pdf.set_margins(56, 56, 56)
    pdf.set_auto_page_break(auto=False)
    pdf.add_page()
    align = "R" if rtl else "L"
    for paragraph in text.split("\n"):
        if paragraph.strip():
            pdf.multi_cell(0, 18, paragraph, align=align, new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.ln(10)
    return pdf


def _page_bytes(text: str, font_path: str, rtl: bool) -> bytes:
    return bytes(_page_pdf(text, font_path, rtl).output())


def build_sample(
    path: Path, *, pages: list[str], scanned: str, font_path: str, rtl: bool
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    for text in pages:
        with pymupdf.open(stream=_page_bytes(text, font_path, rtl), filetype="pdf") as page_doc:
            document.insert_pdf(page_doc)
    # scanned page: render the shaped page to an image and place the image only
    with pymupdf.open(stream=_page_bytes(scanned, font_path, rtl), filetype="pdf") as page_doc:
        pixmap = page_doc[0].get_pixmap(dpi=300)
    page = document.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=pixmap.tobytes("png"))
    document.save(path, garbage=3, deflate=True)
    document.close()
    return path


def build_arabic_sample(path: Path) -> Path:
    return build_sample(
        path, pages=ARABIC_PAGES, scanned=ARABIC_SCANNED_PAGE, font_path=ARABIC_FONT, rtl=True
    )


def build_english_sample(path: Path) -> Path:
    return build_sample(
        path, pages=ENGLISH_PAGES, scanned=ENGLISH_SCANNED_PAGE, font_path=LATIN_FONT, rtl=False
    )
