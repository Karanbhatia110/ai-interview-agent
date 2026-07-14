"""Render the final_report dict as a downloadable PDF."""
from fpdf import FPDF


def build_report_pdf(report: dict, output_path: str) -> str:
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Interview Readiness Report", ln=True)

    pdf.set_font("Helvetica", "", 12)
    pdf.ln(2)
    pdf.cell(0, 8, f"Role: {report['role']}", ln=True)
    pdf.cell(0, 8, f"Questions Asked: {report['questions_asked']}", ln=True)
    pdf.cell(0, 8, f"Average Score: {report['average_score']}/10", ln=True)
    pdf.cell(0, 8, f"Interview Readiness: {report['interview_readiness_score']}/100", ln=True)

    def section(title: str, items: list[str]):
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, title, ln=True)
        pdf.set_font("Helvetica", "", 11)
        if not items:
            pdf.cell(0, 6, "-", ln=True)
        for item in items:
            pdf.multi_cell(0, 6, f"- {item}")

    section("Skills Detected", report["skills_detected"])
    section("Strong Areas", report["strong_areas"])
    section("Weak Areas", report["weak_areas"])
    section("Learning Recommendations", report["learning_recommendations"])

    pdf.output(output_path)
    return output_path
