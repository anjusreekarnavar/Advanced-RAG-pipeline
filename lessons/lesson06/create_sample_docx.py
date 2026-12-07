from docx import Document

document=Document()

document.add_heading("IT security policy",level=1)

document.add_paragraph(
    "Employees must use multi-factor authentication "
    "when accessing company systems."
)

document.add_paragraph(
    "Passwords must not be shared with other employees."
)

document.add_paragraph(
    "All security incidents must be reported to the IT team."
)

document.save("/Users/s5284664/RAG/research-rag/lessons/lesson06/it_security_policy.docx")
