"""Generate demo/sample-scholarship-circular.pdf (8 pages, fictional).

    pip install fpdf2
    python demo/make_sample_pdf.py

The organisation, scheme, phone numbers, addresses and dates are all made up.
Every page is marked "SAMPLE - FICTIONAL". Text is plain ASCII so that PDF
text extraction gives clean output (no mojibake).

Where the answers are (physical page numbers):
    p1 purpose of the scheme      (decoy: an old 2019 closing date)
    p2 eligibility                p3 how to apply (decoy: opening date)
    p4 LAST DATE to apply         (decoy: correction-window date)
    p5 documents required         p6 stipend / amount / fee
    p7 helpdesk / contact         p8 selection list, renewal
                                  (decoy: another scheme's last date)
"""

from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parent / "sample-scholarship-circular.pdf"
TITLE = "Nilavu Merit Scholarship 2027 - Circular NET/SCH/2027/01"
MARK = "SAMPLE - FICTIONAL DOCUMENT. Not a real scholarship. Made for a software demo."

PAGES = [
    ("Nilavu Merit Scholarship 2027: Information Circular", [
        "Circular No. NET/SCH/2027/01, dated 15 December 2026. Issued by the Nilavu "
        "Education Trust, a fictional charitable trust invented for this demo.",
        "1. Purpose of the scholarship. The Nilavu Merit Scholarship helps students from "
        "low-income families continue their undergraduate studies without dropping out for "
        "financial reasons. The aim is to support bright students who might otherwise leave "
        "college to work, so that they can finish a degree in arts, science, commerce, "
        "engineering or nursing.",
        "2. Who runs the scheme. The scheme is funded and managed by the Nilavu Education "
        "Trust. The Trust does not charge any agent or middleman, and no one can promise "
        "selection in exchange for money.",
        "3. Background. The scheme was first started in 2019. In that first year only 50 "
        "students were supported, and applications closed on 30 September 2019. This "
        "circular replaces all earlier circulars.",
    ]),
    ("Section 4. Eligibility: who can apply", [
        "A student can apply only if all of the following conditions are met:",
        "(a) The student has passed Class 12 with at least 60 percent marks (55 percent for "
        "students with disabilities).",
        "(b) The total annual family income from all sources is not more than Rs. 3,00,000.",
        "(c) The student is joining the first year of a full-time undergraduate course in a "
        "recognised college in India for the academic year 2027-28.",
        "(d) The student is not receiving any other scholarship for the same year.",
        "Students in part-time, distance or correspondence courses are not eligible.",
    ]),
    ("Section 5. How to apply online", [
        "Step 1: Visit the scholarship portal at https://scholarship.example.org and register "
        "with your mobile number and email ID.",
        "Step 2: Log in and fill in your personal, academic and bank details.",
        "Step 3: Upload the documents listed in Section 7.",
        "Step 4: Check all details, submit the form and download the acknowledgement slip.",
        "Paper (offline) applications are not accepted. The online application window opens "
        "on 5 January 2027. Registration on the portal is open from 2 January 2027.",
    ]),
    ("Section 6. Important dates", [
        "Last date to apply: the last date to submit the online application is 20 February "
        "2027, 5:00 PM. Applications received after the last date will not be considered "
        "under any circumstances.",
        "Correction window: students who have already submitted can edit their application "
        "until 25 February 2027. New applications cannot be submitted in this window.",
        "College verification: colleges must verify all applications by 10 March 2027.",
    ]),
    ("Section 7. Documents required", [
        "Keep scanned copies (PDF or JPG, under 200 KB each) of the following documents:",
        "1. Class 12 mark sheet.",
        "2. Family income certificate issued by the Tahsildar or a competent authority, dated "
        "on or after 1 April 2026.",
        "3. College admission letter or fee receipt for 2027-28.",
        "4. Aadhaar card or any other government photo ID.",
        "5. First page of the student's own bank passbook showing account number and IFSC.",
        "6. A recent passport-size photograph.",
        "7. Disability certificate, if applicable.",
        "Applications with missing or unreadable documents will be rejected.",
    ]),
    ("Section 8. Scholarship amount and payment", [
        "Each selected student receives:",
        "- a monthly stipend of Rs. 4,000 for 10 months of the academic year;",
        "- a book and laptop allowance of Rs. 12,000 per year;",
        "- tuition fees up to Rs. 50,000 per year, paid directly to the college.",
        "The total benefit is up to Rs. 1,02,000 per year. There is no application fee.",
        "Money is paid by bank transfer to the student's own bank account in the first week "
        "of every month, starting July 2027.",
    ]),
    ("Section 9. Helpdesk and contact details", [
        "For any question about this scholarship, contact the Nilavu helpdesk.",
        "Phone: 000-1234-5678 (sample number), Monday to Saturday, 9:30 AM to 6:00 PM.",
        "Email: helpdesk@scholarship.example.org",
        "Address: Scholarship Cell, Nilavu Education Trust, 12 Example Road, Sample Nagar "
        "600000 (fictional address).",
        "Please mention your application number in every email. Replies are usually sent "
        "within 3 working days. If you are not satisfied with the reply, write to the "
        "Grievance Officer at grievance@scholarship.example.org.",
    ]),
    ("Section 10. Selection, results and renewal", [
        "Selection: applications are verified by colleges and a merit list is prepared using "
        "Class 12 marks. When marks are equal, the student with the lower family income gets "
        "priority. The provisional list of selected students will be published on the portal "
        "on 31 March 2027. Selected students will also be informed by SMS and email. The "
        "final list will be published on 30 April 2027.",
        "Renewal: the scholarship is renewed every year if the student passes all subjects "
        "and has at least 75 percent attendance.",
        "Other schemes of the Trust: the Nilavu Sports Grant 2027 is a different scheme with "
        "its own form. The last date to apply for the Sports Grant is 15 March 2027.",
    ]),
]


class CircularPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(170, 0, 0)
        self.cell(0, 6, MARK, align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "", 8)
        self.cell(0, 6, f"{TITLE} | SAMPLE - fictional | Page {self.page_no()} of {{nb}}",
                  align="C")


def build(out: Path = OUT) -> Path:
    pdf = CircularPDF(format="A4")
    pdf.set_title("Nilavu Merit Scholarship 2027 (SAMPLE - fictional)")
    pdf.set_author("Fictional demo document")
    pdf.set_creation_date(datetime(2026, 12, 20, tzinfo=timezone.utc))  # reproducible file
    pdf.set_auto_page_break(auto=True, margin=20)
    for heading, paragraphs in PAGES:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 14)
        pdf.multi_cell(0, 8, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
        pdf.set_font("Helvetica", "", 11)
        for para in paragraphs:
            para.encode("ascii")  # fail fast on smart quotes / dashes
            pdf.multi_cell(0, 6, para, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
    if pdf.page_no() != len(PAGES):
        raise RuntimeError(f"expected {len(PAGES)} pages, got {pdf.page_no()}")
    pdf.output(str(out))
    return out


if __name__ == "__main__":
    print(f"Wrote {build()}")
