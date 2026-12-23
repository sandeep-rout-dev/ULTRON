"""Texts for the window check, written for it by hand. None of them come from the practice words or from another test, and practice must never use them."""
PEOPLE = ["Neha Kulkarni", "Arvind Menon", "Lakshmi Iyer", "Daniel Foster", "Sofia Rossi", "Kenji Watanabe", "Amelia Clarke", "Zoya Siddiqui", "Harish Patel",
          "Ingrid Larsen", "Tanvi Joshi", "Bilal Khan", "Olivia Brandt", "Mateo Alvarez", "Ritika Sen", "Yusuf Demir", "Paula Ortiz", "Gaurav Mishra", "Isha Nair", "Leo Fischer"]

FILES = ["Invoice_0871.pdf", "holiday-photos.zip", "main_window.py", "README.md", "Thesis draft 3.docx", "meeting 12-11.m4a", "budget2027.xlsx", "IMG_20261104_1832.jpg",
         "setup-x64.exe", "notes.txt", "train_log.csv", "styles.css", "index.html", "Rent agreement (signed).pdf", "backup_2026-11-30.7z", "logo-dark.svg", "config.toml",
         "Physics Unit 4.pptx", "ticket_PNR8412075.pdf", "requirements.txt", "Passport scan.png", "Lab report 07.docx", "playlist.m3u8", "schema_v2.sql", "Electricity bill Nov.pdf",
         "old_resume_final2.docx", "voice memo 15.wav", "server-errors.log", "Timetable Sem 5.xlsx", "keyboard_layout.json", "wallpaper_4k.jpg", "todo.md", "Minutes 03-12-2026.docx"]

KINDS_OF_FILE = {"pdf": "PDF Document", "zip": "Compressed folder", "py": "Python file", "md": "Markdown file", "docx": "Word Document", "m4a": "Audio file", "xlsx": "Excel Worksheet",
                 "jpg": "JPG File", "exe": "Application", "txt": "Text Document", "csv": "CSV file", "css": "Style sheet", "html": "Web page", "7z": "7Z File", "svg": "SVG Image",
                 "toml": "TOML file", "pptx": "Presentation", "png": "PNG File", "m3u8": "Playlist", "sql": "SQL file", "wav": "Audio file", "log": "Log file", "json": "JSON file"}

MENUS = [["File", "Edit", "Format", "View", "Help"], ["File", "Edit", "Selection", "View", "Go", "Run", "Terminal", "Help"], ["File", "Home", "Insert", "Layout", "References", "Review", "View"],
         ["Game", "Options", "Tools", "Help"], ["Library", "Playback", "Audio", "Video", "Subtitles", "Tools"], ["Archive", "Commands", "Favourites", "Settings", "Help"]]

FORM = [("Full name:", None), ("Email:", ["t.joshi84@mailbox.example", "harish_patel@school.example", "ingrid.larsen@post.example", "zoya.s@work.example"]),
        ("Phone:", ["+91 98310 44572", "+47 412 06 938", "033-2461 7705", "+1 (415) 555-0136"]), ("Date of birth:", ["14-07-2003", "2 Feb 1998", "1999-10-21", "30/08/2001"]),
        ("Address:", ["12/B Lake View Road, Kolkata 700029", "Flat 407, Tower C, Sector 62, Noida", "81 Mill Lane, Leeds LS2 7EW", "Plot 5, Salt Lake, Kolkata 700091"]),
        ("Account no.:", ["3107 5529 8841", "SBIN0011734", "IN-20457-X", "0091 6624 1375"]), ("Amount due:", ["₹12,480.00", "Rs 3,915.75", "$249.99", "€1,078.40"]),
        ("Save to:", ["D:\\Work\\Clients\\2027", "C:\\Program Files\\Common", "E:\\backup\\laptop", "\\\\NAS01\\media\\films"]), ("Server:", ["192.168.1.24:8080", "db-02.internal", "10.0.0.7", "localhost:5432"]),
        ("Version:", ["4.18.2 (build 9107)", "2.0.0-beta.3", "11.0.26100", "v0.9.14"]), ("Language:", ["English (India)", "English (UK)", "Deutsch", "Italiano"]),
        ("Password hint:", ["first pet, all lower case", "street + 2 digits", "ask Isha", "none"]), ("Copies:", ["1", "2", "3", "12"]), ("Scale:", ["100%", "125%", "75%", "Fit to page"])]

CHECKS = ["Remember my choice", "Start with Windows", "Show line numbers", "Open links in a new tab", "Keep a copy of every file", "Use system colours", "Ask before closing", "Hide empty folders",
          "Check spelling while typing", "Include subfolders", "Only on Wi-Fi", "Verify after writing", "Play sound when finished"]

BUTTONS = [["OK", "Cancel", "Apply"], ["Save", "Discard"], ["Back", "Next", "Cancel"], ["Yes", "No"], ["Install", "Cancel"], ["Browse...", "Start", "Close"], ["Try again", "Skip", "Stop"]]

STATUS = [["Ln 12, Col 40", "100%", "Windows (CRLF)", "UTF-8"], ["34 items", "2 selected", "18.6 MB"], ["Ready", "Page 3 of 11", "2,418 words"], ["Connected", "72.4 KB/s", "00:14:09"],
          ["main*", "0 errors, 3 warnings", "Python 3.12", "Spaces: 4"]]

NOTES = ["Dentist on Tuesday, 5 January at 10:15 am", "Pay the electricity bill: Rs 1,862.40 before the 28th", "Train 12842 leaves platform 7 at 21:35, coach S4, seat 31",
         "- new tyres for the bicycle (26 inch)", "- ask Arvind for the hall ticket", "- return the drill to Mr. Fischer", "Wi-Fi at the hostel: Guest_5G, no password after 11 pm",
         "Total so far: 14 of 20 chapters, 70%", "1) back up the phone  2) reset it  3) sell it", "Formula: area = 1/2 x base x height", "Room 214, second floor, left of the lift",
         "Prices: tea 15, coffee 25, lunch 90 (Fridays 110)", "Q3 sales up 8.2%, costs down 1.7%", "Don't forget: the lab closes at 6 pm!", "Flight AI-773, terminal 2, gate 14B",
         "Will it rain on Sunday? 40% chance after 4 pm", "Sofia's new number: +39 348 771 2290", "Parcel no. EJ 5180 7726 3 IN, due Thursday", "Recipe: 250 g flour, 3 eggs, 1 cup of milk",
         "Password rules: 12 letters or more, 1 digit, 1 sign", "Meet Ritika & Leo at the main gate, 7:45 am", "Exam centre: Block II, hall 11, row L", "* oil change at 45,000 km",
         "Rent: 8,500 + water 300 + net 599 = 9,399", "See https://docs.example.net/guide/install.html", "D:\\Work\\Clients\\2027\\offer_v7 (final).docx", "Bring: ID card, 2 photos, black pen",
         "Order #40-88213 was sent on 19 December", "Battery: 81%, about 5 h 20 min left", "Call Lakshmi back, she rang twice", "Backup finished: 12,804 files, 0 errors"]

SETTINGS = [("Display", "Monitors, brightness, night light, display profile", ""), ("Sound", "Volume levels, output, input, sound devices", ""), ("Notifications", "Alerts from apps and system, do not disturb", "On"),
            ("Power & battery", "Sleep, battery usage, battery saver", "81%"), ("Storage", "Storage space, drives, clean-up rules", "187 GB of 476 GB used"), ("Night light", "Use warmer colours to help you sleep", "Off until 9:00 PM"),
            ("Scale", "Change the size of text, apps and other items", "150% (Recommended)"), ("Screen resolution", "Adjust it to fit your connected display", "1920 × 1200"), ("Text size", "Text size that appears throughout Windows", "100%"),
            ("Bluetooth & devices", "Mouse, keyboard, pen", "2 connected"), ("Startup apps", "Apps that start when you sign in", "7 of 19 on"), ("Date & time", "Set time automatically", "On"),
            ("Default save location", "New documents will save to", "Local Disk (D:)"), ("Airplane mode", "Stop all wireless communication", "Off"), ("Data usage", "Last 30 days", "41.7 GB"),
            ("Optional updates", "Feature, quality and driver updates", "3 available"), ("Turn off my screen after", "On battery power, plugged in", "10 minutes")]

MAILS = [("Neha Kulkarni", "Slides for Monday", "I moved the chart to page 6 and fixed the totals, please check.", "10:42 AM"), ("City Library", "Two books are due on 4 January", "Renew online or call 0674-255 1180.", "9:17 AM"),
         ("Kenji Watanabe", "Re: Interview on 8 January", "3:30 pm works for me. Which room, 11 or 12?", "Yesterday"), ("Power Company", "Your bill of ₹1,862.40 is ready", "Pay by 28 December to avoid a late fee of ₹50.", "Yesterday"),
         ("Olivia Brandt", "Trip photos", "All 143 pictures are in the shared folder now!", "Mon"), ("Build server", "[main] build #2197 failed", "test_parser.py: 2 failed, 311 passed in 48.6s", "Mon"),
         ("Bilal Khan", "Hostel form", "Fill in lines 1-7 and sign page 2, that's all.", "Sun"), ("Exam Cell", "Hall tickets for semester 5", "Download it from the portal between 2 and 9 January.", "19 Dec"),
         ("Paula Ortiz", "Invoice I-2041", "Attached is the invoice for $1,310.00 (15 hours).", "18 Dec"), ("Mateo Alvarez", "Football on Saturday?", "Il Cortile at 6, or the pitch behind Hall III?", "17 Dec"),
         ("Bookshop", "Your order has shipped", "Tracking no. EJ518077263IN, arriving 24-26 Dec.", "17 Dec"), ("Isha Nair", "Lost: blue bottle", "I left it in lab 1L last Friday. Has anyone seen it?", "16 Dec")]

SHOP = [("Wireless mouse, 2.4 GHz, silent clicks", "₹749.00", "4.3 (2,118)", "Free delivery by Sat, 26 Dec"), ("USB-C cable 60 W, 2 m, braided", "₹299.00", "4.1 (9,804)", "Get it tomorrow"),
        ("Desk lamp with 3 light colours", "₹1,199.00", "4.5 (632)", "Only 4 left in stock"), ("Laptop stand, aluminium, 10-17 inch", "₹1,549.00", "4.4 (3,377)", "Save 22% with coupon"),
        ("Notebook A5, ruled, 192 pages (pack of 3)", "₹265.00", "4.2 (1,045)", "Free delivery over ₹499"), ("SSD 1 TB, 7,300 MB/s, PCIe 4.0", "₹6,890.00", "4.6 (12,260)", "EMI from ₹334 a month"),
        ("Power bank 20,000 mAh, 22.5 W", "₹1,899.00", "4.0 (871)", "10 days replacement"), ("Mechanical keyboard, 87 keys, brown switches", "₹3,450.00", "4.3 (418)", "Sold by KeyHouse Pvt Ltd")]

CHAT = [("Zoya", "are you coming to the 11:30 lecture?", "11:02"), ("me", "yes, save me a seat please", "11:03"), ("Zoya", "ok, hall 3, row F. bring the lab file!", "11:03"), ("Gaurav", "I'll be 5 min late, bus no. 24 is stuck again", "11:09"),
        ("me", "no problem, he always starts late", "11:10"), ("Zoya", "Did anyone finish question 7(b)?", "11:14"), ("Gaurav", "answer is 0.0625, i.e. 1/16", "11:15"), ("me", "I got 1/8... let me check line 4", "11:17"),
        ("Zoya", "you forgot to square it :)", "11:18"), ("me", "Oh. Right! Thanks a lot", "11:18"), ("Gaurav", "Sending the PDF now, it is 14 pages", "11:21"), ("Zoya", "lab_file_unit4.pdf  2.3 MB", "11:22")]

CODE_PY = ["import csv", "import json", "from pathlib import Path", "", "LIMIT = 250", "ROOT = Path(\"D:/Work/reports\")", "", "def load_rows(name: str) -> list[dict]:", "    \"\"\"Read one file; empty lines are skipped.\"\"\"",
           "    with open(ROOT / name, encoding=\"utf-8\") as f:", "        return [json.loads(line) for line in f if line.strip()]", "", "def total(rows, key=\"price\"):", "    # prices are kept in paise",
           "    return sum(int(r[key]) for r in rows) / 100", "", "class Report:", "    def __init__(self, title, rows=None):", "        self.title = title", "        self.rows = rows or []", "",
           "    def lines(self):", "        for i, r in enumerate(self.rows[:LIMIT], 1):", "            yield f\"{i:>3}  {r['item']:<20} {r['price']:8.2f}\"", "", "if __name__ == \"__main__\":",
           "    rows = load_rows(\"december.jsonl\")", "    print(len(rows), \"rows, total\", total(rows))", "    assert all(r[\"qty\"] >= 0 for r in rows)"]

CODE_JS = ["const fs = require('fs');", "const express = require(\"express\");", "", "const app = express();", "const PORT = process.env.PORT || 3000;", "", "// one entry for every open page", "let pages = {};", "",
           "app.get('/api/pages/:id', (req, res) => {", "  const page = pages[req.params.id];", "  if (!page) {", "    return res.status(404).json({ error: 'not found' });", "  }", "  res.json({ ...page, seen: Date.now() });", "});", "",
           "function clean(list) {", "  return list.filter((x) => x && x.length > 1)", "             .map((x) => x.trim().toLowerCase());", "}", "", "app.listen(PORT, () => {", "  console.log(`listening on ${PORT}`);", "});",
           "module.exports = { app, clean };"]

HEADINGS = ["Weekly report", "Things to do", "How to get there", "Minutes of the meeting", "Results of test II", "Important dates", "House rules", "Reading list", "Travel plan, January", "Frequently asked questions"]
