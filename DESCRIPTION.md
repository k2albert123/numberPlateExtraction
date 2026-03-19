Y3 Practical Assignment
Car Number Plate Extraction System
1.Reference
You must read the following book and implement what it describes:
Car Number Plate Extraction in Three Steps — Detection, Alignment, and OCR
By Gabriel Baziramwabo
Available on ResearchGate:
https://www.researchgate.net/publication/401839465_Car_Number_Plate_Extraction_in_Three_Steps
2.Objective
Implement a complete number plate recognition pipeline as described in the book.
Your system must:
1. Capture frames from a camera
2. Detect a license plate
3. Align the plate (perspective correction)
4. Extract characters using Tesseract OCR
5. Validate the plate format
6. Confirm the plate after multiple observations
7. Save confirmed plates to a file
3. Real-World Practice Requirement
You must test your system using real vehicles.
Cars parked at the school parking area can be used.
Rules:
● Ask the vehicle owner for permission before testing.
● Explain that it is a school project.
● Use only the plate for testing, not personal information.
● A laptop webcam is acceptable.
1
4. Minimum Testing
Test your system on multiple vehicles and show that it works in real conditions.
Your program must demonstrate:
● plate detection
● plate alignment
● OCR result
● final confirmed plate
5. GitHub Submission
Push your project to GitHub.
Suggested structure:
anpr-project/
│
├── README.md
├── requirements.txt
│
├── src/
│ ├── detect.py
│ ├── align.py
│ ├── ocr.py
│ ├── validate.py
│ └── main.py
│
├── data/
│ └── plates.csv
│
└── screenshots/
├── detection.png
├── alignment.png
└── ocr.png
The README must include:
● explanation of the pipeline
● installation instructions
● screenshots of results
2
6. Quiz Submission
After pushing your project, complete the quiz form and submit:
● your name[my names are KWIZERA Albert]
● your class[Y3C]
● your GitHub repository URL[to be generated after pushing the codes to github]
The quiz will also include questions about the concepts in the book.
7. Final Reminder
To successfully complete this assignment, follow the full process:
Read the book → Implement the system → Test on real license plates → Push your
project to GitHub → Submit the quiz with your repository URL.
Both practical implementation and understanding of the concepts from the book are
required.