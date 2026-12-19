"""Generate representative sample documents for the third domain: Finance & Compliance."""

from pathlib import Path
import docx
import pandas as pd


def create_pdf(output_path: Path, title: str, paragraphs: list[str]) -> None:
    """Generate a valid single-page PDF document with wrapped paragraphs."""
    stream_content = ["BT", "/F1 16 Tf", "50 750 Td", f"({title}) Tj", "/F1 10 Tf", "0 -24 Td"]
    for para in paragraphs:
        words = para.split()
        line = []
        for w in words:
            if len(" ".join(line + [w])) > 80:
                safe = " ".join(line).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                stream_content.append(f"({safe}) Tj")
                stream_content.append("0 -14 Td")
                line = [w]
            else:
                line.append(w)
        if line:
            safe = " ".join(line).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream_content.append(f"({safe}) Tj")
            stream_content.append("0 -18 Td")

    stream_content.append("ET")
    stream_bytes = "\n".join(stream_content).encode("latin-1")

    obj4 = b"4 0 obj\n<< /Length " + str(len(stream_bytes)).encode("ascii") + b" >>\nstream\n" + stream_bytes + b"\nendstream\nendobj\n"
    obj1 = b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    obj2 = b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
    obj3 = b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
    obj5 = b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"

    header = b"%PDF-1.4\n"
    o1 = len(header)
    o2 = o1 + len(obj1)
    o3 = o2 + len(obj2)
    o4 = o3 + len(obj3)
    o5 = o4 + len(obj4)
    xref_pos = o5 + len(obj5)

    xref = (
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        + f"{o1:010d} 00000 n \n".encode("ascii")
        + f"{o2:010d} 00000 n \n".encode("ascii")
        + f"{o3:010d} 00000 n \n".encode("ascii")
        + f"{o4:010d} 00000 n \n".encode("ascii")
        + f"{o5:010d} 00000 n \n".encode("ascii")
    )
    trailer = b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n" + str(xref_pos).encode("ascii") + b"\n%%EOF\n"
    output_path.write_bytes(header + obj1 + obj2 + obj3 + obj4 + obj5 + xref + trailer)


def generate_finance_compliance_docs(base_dir: Path) -> None:
    target = base_dir / "finance_compliance"
    target.mkdir(parents=True, exist_ok=True)

    # 1. TXT Document
    (target / "expense_reimbursement_policy.txt").write_text(
        """# Corporate Expense Reimbursement Policy

1. Purpose and Submission Window
Employees must submit all business travel and client expense claims within 30 calendar days of transaction settlement. Itemized receipts are mandatory for any single expense exceeding $25.

2. Daily Meal Per Diem and Lodging Limits
- Domestic meal per diem cap: $75 per day (alcohol excluded).
- International meal per diem cap: $110 per day.
- Standard hotel lodging limit: $240 per night before taxes unless pre-approved for high-cost metro conferences.

3. Approval Thresholds
- Claims up to $500 require direct line-manager approval.
- Claims between $501 and $5,000 require both department head and finance controller sign-off.
- Claims above $5,000 require Chief Financial Officer (CFO) dual authorization prior to disbursement.
""",
        encoding="utf-8",
    )

    # 2. DOCX Document
    doc = docx.Document()
    doc.add_heading("Vendor Onboarding and Procurement Standard Operating Procedure", level=1)
    doc.add_paragraph(
        "All third-party suppliers must complete compliance screening and financial verification before any Purchase Order (PO) is issued. Unregistered vendors are blocked automatically in the accounts payable ledger."
    )
    doc.add_heading("Step-by-Step Vendor Onboarding Workflow", level=2)
    doc.add_paragraph(
        "Step 1: Collect signed W-9 or W-8BEN tax form, banking ACH verification letter, and certificate of liability insurance. "
        "Step 2: Run automated sanctions and conflict-of-interest screening through the Compliance Portal. "
        "Step 3: Obtain procurement officer review and security risk clearance for vendors handling customer data. "
        "Step 4: Activate vendor profile in ERP and issue a formal Purchase Order number prior to invoice submission."
    )
    doc.add_heading("Procurement Tier Comparison", level=2)
    table = doc.add_table(rows=1, cols=4)
    hdr = table.rows[0].cells
    hdr[0].text = "Procurement Tier"
    hdr[1].text = "Spend Range"
    hdr[2].text = "Competitive Bids Required"
    hdr[3].text = "Approval Authority"
    rows = [
        ("Standard Micro-Purchase", "$0 to $2,500", "1 written quote", "Department Manager"),
        ("Mid-Tier Procurement", "$2,501 to $25,000", "3 competitive quotes", "Procurement Director"),
        ("Enterprise RFP Contract", "Above $25,000", "Formal RFP & legal review", "VP Finance and Legal Counsel"),
    ]
    for tier, rng, bids, auth in rows:
        rc = table.add_row().cells
        rc[0].text = tier
        rc[1].text = rng
        rc[2].text = bids
        rc[3].text = auth
    doc.save(target / "vendor_onboarding_sop.docx")

    # 3. CSV Document
    pd.DataFrame([
        {"cost_center": "CC-101 Engineering", "quarter": "Q1", "budget_usd": 450000, "actual_usd": 462000, "variance_pct": "+2.7%", "status": "Review"},
        {"cost_center": "CC-204 Cloud Infra", "quarter": "Q1", "budget_usd": 300000, "actual_usd": 285000, "variance_pct": "-5.0%", "status": "Under Budget"},
        {"cost_center": "CC-309 Compliance", "quarter": "Q1", "budget_usd": 180000, "actual_usd": 179500, "variance_pct": "-0.3%", "status": "On Track"},
        {"cost_center": "CC-412 Marketing", "quarter": "Q1", "budget_usd": 220000, "actual_usd": 248600, "variance_pct": "+13.0%", "status": "Escalated"},
    ]).to_csv(target / "quarterly_budget_variance.csv", index=False)

    # 4. PDF Document
    create_pdf(
        target / "financial_audit_controls.pdf",
        "Sarbanes-Oxley (SOX) Internal Financial Audit Controls",
        [
            "This compliance reference defines mandatory internal controls for financial reporting accuracy.",
            "Segregation of Duties: The employee requesting a vendor payment must never be the same individual who approves or reconciles the disbursement.",
            "Journal Entry Review: Manual general ledger adjustments exceeding $10,000 require documented controller sign-off within five business days.",
            "Audit Trail Retention: Financial ledger exports, approval logs, and bank reconciliations must be retained immutably for seven years.",
            "Quarterly Access Audits: Finance ERP user permissions must be recertified every quarter and terminated employees revoked within four hours."
        ],
    )


if __name__ == "__main__":
    generate_finance_compliance_docs(Path("sample_documents"))
    print("Finance & Compliance sample documents generated.")
