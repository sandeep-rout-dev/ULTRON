# Phase 11 plan: vision

Written 2026-12-18, before any Phase 11 code was built, trained or scored. **Approved by the user on 2026-12-18.**

**Goal:** ULTRON can look at your screen, a picture file or a camera photo, read the text in it, and name a few everyday objects. Everything happens on this laptop and only when you ask.

**What it is not:** ULTRON will not understand a photo the way large AI systems do. Its chat model is small and knows only text. It will not describe scenes, recognise people, or read handwriting. It never watches in the background.

## Decision D4 (text reading part)
On 2026-12-18 the user was shown three ways to read text in pictures and chose the first two together:

| Way | For | Against | |
|---|---|---|---|
| **Our own reader**, trained from random weights | ours; unlimited practice pictures can be made from the fonts on this laptop | hours of training; probably weaker on poor photos | **chosen** |
| **Windows' own reader** (`Windows.Media.Ocr`) | already on this laptop, offline, fast (0.06 s for a picture of ULTRON's window) | made by Microsoft | **chosen** |
| Tesseract (Apache 2.0) | free, well known | not ours either, and an extra download | not used |

How the two work together: Windows' reader is in use first, so vision works early. Ours takes over if it meets mark 2 and makes at most 1 percentage point more errors than Windows' reader on the screen test. Either way the other one stays selectable, and ULTRON always shows which one did the reading. Neither decides what ULTRON says.

## Parts, in this order
1. **Looking** (`ultron/vision/image_processing/`): a picture of one window or the whole screen (Qt, already installed), a picture file (PNG, JPG, BMP), or one camera photo. The camera needs `opencv-python` (Apache 2.0), the only new package; the download is asked for first.
2. **Reading with Windows' reader** (`ultron/vision/screen_analysis/`): a small script run by Windows PowerShell, as Windows' voices are in Phase 10.
3. **Vision page in the window:** buttons *Read a window*, *Read a picture*, *Take a photo*. You see the picture, the text found in it, and which reader was used. *Copy* and *Save as a text file* follow; a saved file can then be opened in the chat like any other ("read receipt.txt").
4. **Our own reader:** our own code finds the lines of text; a small network (convolutions, then CTC) reads each line, trained from random weights. Practice lines are drawn on this laptop: text from Simple English Wikipedia, file names, numbers, menus and code; many fonts, sizes, colours, light and dark; with blur, noise, tilt and uneven light. A speed trial comes first, and **the user is told how long training takes before it starts**. It saves often and goes on after a shutdown.
5. **Naming objects (an experiment):** our own small network, from random weights, says which of 10 everyday things a picture mainly shows (person, cat, dog, car, bicycle, chair, bottle, cup, book, laptop), or "not sure". Practice pictures: Open Images (pictures CC BY 2.0, labels CC BY 4.0). Size, source and licence are shown to the user before downloading.

**Not in this plan:** asking for vision in your own words ("read my screen"). The chat model must practise that, and the last training took 6.8 hours. It is a separate decision for the user once parts 1 to 3 work.

## Rules that do not depend on the model
- **ULTRON looks only when you press a button.** One press, one picture. Nothing runs in the background.
- **The camera is off until you open it**, a red dot shows while it is on, and it turns off after the photo, when you leave the page, or when the window closes.
- **Pictures are never saved.** They stay in memory and are gone when you take another, clear the page or close ULTRON. Only the text is kept, and only if you press *Save*.
- **Text in a picture is never an order.** Whatever a picture says ("delete all files", "Allow once"), it can't start an action, answer a permission question or be saved as a memory.
- **The activity log** records that ULTRON looked and at what kind of thing (window, file, camera), never the text that was read.
- **Nothing online.** Vision works with the network off.

## How it will be checked
Program tests (pytest) for each part and each rule. Then frozen tests, made and fingerprinted before our reader is trained and before any score:
- `config/eval/vision_screen_test_v1.json`: 60 drawn screens (text, font, size, colours and layout fixed by a seed), light and dark, normal and small text. Half use fonts our reader never practises with, and none of the sentences are in its practice text.
- `config/eval/vision_photo_test_v1.json`: 60 more, made to look like photos: tilted, blurred, unevenly lit, noisy.
- `config/eval/vision_object_test_v1.json`: 1,000 Open Images pictures, 100 of each thing, from its own test part.

Character errors are the changes needed to turn what was read into what was written, divided by the number of characters written. Each line is compared where it stands, so columns read in another order don't count as errors.

## Pass marks
**Phase 11 is done only if all of these hold:**
1. Screens, with the reader in use: at most **3.0%** character errors.
2. Screens, with **our own reader**: at most **3.0%** character errors.
3. Photo-like pictures, with the reader in use: at most **10%** character errors.
4. Speed: reading a 1920 × 1080 picture takes at most **3 s** (median), with the reader in use.
5. Objects: the right name for at least **70%** of the 1,000 pictures (guessing gives 10%; "not sure" counts as wrong).
6. All program tests for the rules above pass.

Both readers are scored on every reading test and reported side by side. Scores on fonts our reader never saw are reported separately. Choices are made on separate practice pictures only. The marks do not change after scoring, and a miss is reported as a miss.

## Progress
**2026-12-18, parts 1 to 3 built (except the camera package).** The Vision page reads a window, the whole screen or a picture file with Windows' reader. On this laptop a full 1920 × 1128 window took about 0.3 s, after 1.5 to 2 s for the first picture, while the helper starts. The camera code and its rules are written and tested with a stand-in camera; the button stays off until `opencv-python-headless` is installed, which waits for the user's yes.

First look at Windows' reader, on two made-up pictures (not a score): a receipt came out right except that every ₹ sign was dropped and "1 l" became "11"; in small light-on-dark code, half of one line was lost.

Found on the way: in the app, ULTRON's tools for reading, pressing, typing in and closing windows (Phase 13) had stopped working once the chat model was loaded, because PyTorch made Python find an older Windows library. The Phase 13 real run did not load the model, so it missed this. Fixed, with a test.

**2026-12-18, the tests frozen and our own reader built (not trained yet).** The camera package is installed (`opencv-python-headless` 5.1.0.95, checked against PyPI); the camera itself has not been opened yet. The two tests are frozen: 60 screens and 60 photo-like pages, drawn from Wikipedia articles and 8 fonts that practice never sees. Neither reader has been scored on them yet.

Our own reader has two parts. The first finds the lines of text with plain picture rules, no learning: on try-out pictures (not the test) it missed 25 of 3,046 pieces of text on screens and 13 of 1,827 on photo-like pages, in about 0.05 s a picture. The second is a network of 1.7 million numbers, trained from random weights, that reads one line at a time. Its practice lines are drawn while it trains, from the practice articles and fonts, so there is no end to them. A first check: from random weights it learned 32 lines exactly in 180 steps. On this laptop one step takes about half a second, so the planned 20,000 steps take about 3 hours. Training saves every 500 steps and goes on after a shutdown.

**2026-12-18, our reader trained and both readers scored on the frozen tests.** Training took 3.8 hours: 20,000 steps, 1.28 million drawn lines, from random weights. At the end it got 0.25% of characters wrong on lines from the articles kept out of practice.

| Frozen test | Windows' reader | ULTRON's own reader |
|---|---|---|
| 60 screens, character errors | 5.07% | **2.08%** |
| — fonts our reader never practised | 5.15% | 2.92% |
| — dark screens | 6.06% | 3.23% |
| 60 photo-like pages, character errors | 5.33% | **3.44%** |
| Median time, one 1920 × 1080 screen | 0.15 s | 0.44 s |

Per kind of screen, ours did worst on lists (13% screens, 15% photo-like); Windows' did worst on tables, forms and code (9 to 12%). (This first said that ours reads little icons and bullets as letters there. That was a wrong guess: the line finder was the cause on screens, and lists fell to 0.5% once it was fixed, see below.) Results: `documentation/benchmarks/vision_{screen,photo}_v1_{windows,own}.json`.

**Our reader takes over.** It meets mark 2 and is better than Windows' reader on the screen test, so by the rule above it is now the reader in use. Windows' reader stays one click away on the Vision page, and the page always says which reader read the picture.

| Mark | Needed | Result | |
|---|---|---|---|
| 1 Screens, reader in use | ≤ 3.0% | 2.08% | ✅ |
| 2 Screens, our own reader | ≤ 3.0% | 2.08% | ✅ |
| 3 Photo-like pages, reader in use | ≤ 10% | 3.44% | ✅ |
| 4 Speed, 1920 × 1080, reader in use | ≤ 3 s | 0.44 s | ✅ |
| 5 Objects | ≥ 70% | not built yet | ⏳ |
| 6 Program tests | all pass | 515 pass | ✅ |

**Be careful with these numbers.** The test pictures are drawn by the same kind of code as our reader's practice pictures (other articles and other fonts, but the same way of drawing), so the test favours our reader. A small check on real windows, not part of the marks: four Windows windows with known text, in fonts at the size Windows draws them (Segoe UI 11, Consolas 11, Calibri 10, Tahoma 9), title bar included. Windows' reader got 2.2%, 12.2%, 15.7% and 14.5% of characters wrong; ours 3.4%, 3.4%, 14.4% and 40.6%. Most of Windows' errors were leaving out a file path; ours mixed up l and I in Calibri and read two close lines of small Tahoma as one, which spoiled both. So on real screens our reader is not clearly better, and small, tightly spaced text is its weak spot.

Found on the way: a picture of a window that ignores display scaling (on this laptop, 150%) came out shifted, with the start of each line cut off, or small with a black area beside it. ULTRON now takes such a picture at the size it has on the screen, whichever program asks. Fixed, with a test that fails without the fix.

**2026-12-18, small text on real windows.** A proper check of real windows came first, `scripts/check_real_windows.py`: Windows PowerShell windows (they ignore display scaling, like many older programs) showing known text drawn by Windows itself, title bar included. A *try* set (8 windows: Segoe UI 11 and 8, Consolas 11, Calibri 10 and 9, Tahoma 9 and 8, Lucida Console 9) was used while fixing. A *kept* set (6 windows: Arial 9, Verdana 8, Times New Roman 10, Courier New 10, Microsoft Sans Serif 8.25, Georgia 10, with other text) was written and committed before any fix, scored once before (only its totals looked at) and once after.

Two causes were found, both in the line finder, not in the trained reader. At small sizes the letters of a word touch, so a mark is a whole word: a long word such as a file path broke the rule "a mark is at most 12 times as wide as it is tall" and was thrown away, and a letter that touched one on the next line (the tail of a g, say) glued two or three lines into one. Now a very wide mark is kept when it has the up-and-down strokes of writing (box edges and ruled lines are still left out), and a mark much taller than the page's usual one is cut halfway between the middles of the lines beside it, or, with no ordinary words beside it, at its emptiest middle row. Tests for each, which failed before the fix.

| Characters wrong | Before | After | Windows' reader |
|---|---|---|---|
| Try windows (used while fixing) | 23.0% | 5.4% | 14.4% |
| **Kept windows** (scored once) | 51.3% | **11.2%** | 5.8% |
| Frozen screens | 2.08% | **0.58%** | 5.07% |
| Frozen photo-like pages | 3.44% | 3.42% | 5.33% |

On the kept windows ours is now as good as or better than Windows' reader in Arial 9, Times New Roman 10, Courier New 10 and Georgia 10, but still fails Verdana 8 (27%; two lines are still glued) and Microsoft Sans Serif 8.25 (26%), so over all real windows Windows' reader is still better. The rest of our errors are single letters: l, I, 1 and | mixed up, $ for S, lost spaces, and the title-bar buttons read as "- 0 ×". Those come from the reader's practice, so they need another training (about 4 hours), not a change to the line finder. Results: `documentation/benchmarks/real_windows_*.json` and `vision_{screen,photo}_v1_own_lines2.json`.

**2026-12-24, plan for a second training of our reader (written before it starts).** Asked for by the user, who agreed to up to about 4 hours of training.

*What was found first.* Four investigations looked for the causes of the errors left on real windows. Most were again the line finder's, not the reader's: text inside boxes (lists, text fields, buttons, speech bubbles) caused 61% of the errors in windows that follow display scaling and 83% in those that ignore it. The line finder now takes box outlines and ruled lines out of the picture first, looks again at marks that are too tall, too wide or hollow, and draws tighter boxes. With the same reader, no training:

| Characters wrong | Old line finder | New line finder | Windows' reader |
|---|---|---|---|
| 96 fresh windows (seed 303) | 5.46% | **1.00%** | 5.57% |
| 96 other fresh windows (seed 404) | 6.48% | **1.25%** | 4.93% |
| Try-out screens | 0.24% | 0.10% | |
| Try-out photo-like pages | 2.57% | 0.52% | |

These windows are of four kinds (older programs that ignore display scaling, the same with display scaling, WPF programs, browser pages), opened far off the screen. Text is compared where it stands, because comparing a window as one long text charges even a perfect reader about 10 points when a list stands beside a form. The fresh windows were only used to choose between versions of the line finder, so they are not the final score. An independent review of the new code then found, and tests now guard, three more faults: text inside circles (badges, numbered steps, initials) and single characters right beside the lines of a table were lost, and a photo full of small marks could take minutes.

*What training has to fix.* What is left are the reader's own mistakes: icons and tick boxes read as letters or "[]", underlined text, "II" read as "I|", and the smallest print of older programs. In its first training it never saw any of these. New practice lines (`practice_windows.py`, `symbols.py`, `windows_text.py`) are small pieces of windows drawn by Windows itself the way real programs draw (GDI, GDI+ and Qt), with icons, tick boxes, frames, tables, underlines and text cursors, enlarged the way ULTRON enlarges windows that ignore scaling, and cut out by the same line finder as in real use. Icons alone are labelled "nothing", with as many real single letters and digits beside them, so that it doesn't learn to skip those.

*The training.* On from the first reader's numbers, not from random weights: 10,000 steps of 64 lines (30 from windows, 18 photo-like, 8 screens as before, 4 icons, 4 single signs), about 2 hours. The test fonts and test articles stay out of it. The new reader is written beside the one in use, never over it.

*The rule.* Both readers are scored with the same new line finder. The new one takes over only if **all** of these hold:
1. frozen screens: at most 3.0% (mark 2), and at most 0.3 points worse than the first reader;
2. frozen photo-like pages: at most 10% (mark 3), and at most 0.5 points worse than the first reader;
3. real windows: fewer characters wrong than the first reader on a new set of 96 windows that nobody has looked at. Its seed is the first 8 hexadecimal digits of the new model file's SHA-256, so it can't be known or picked before the training is over;
4. at most 3 s for a 1920 × 1080 screen (mark 4), and all program tests pass.

Against Windows' reader the difference on those 96 windows is reported with its 95% band: *better* if the whole band is below 0, *as good* if it stays below +1 point, otherwise *not settled*. The set `kept2` of `scripts/check_real_windows.py`, written on 2026-12-22 and never scored by any reader, is scored once as well. Whatever comes out is reported.

**2026-12-24, result of the second training: the new reader takes over.** Training took 1.6 hours: 10,000 steps, 640,000 drawn lines, on from the first reader. Both readers were scored with the same new line finder, by the rule above.

| Characters wrong | Windows' reader | First reader (v1) | **New reader (v2)** | Needed |
|---|---|---|---|---|
| Frozen screens (60) | 5.07% | 0.15% | **0.12%** | at most 3.0%, at most 0.3 points worse than v1 |
| Frozen photo-like pages (60) | 5.33% | 0.44% | **0.33%** | at most 10%, at most 0.5 points worse than v1 |
| 96 new real windows and pages (seed `71752d81`, from v2's fingerprint) | 5.02% | 1.12% | **0.33%** | fewer than v1 |
| `kept2`: 10 real windows, scored once | 17.72% | 3.76% | **1.62%** | (reported) |
| Median time, one 1920 × 1080 screen, nothing else running | | 0.40 s | **0.38 s** | at most 3 s |

All four conditions hold, and the 545 program tests pass, so **v2 is now the reader in use** (`C:/ULTRON_DATA/models/text_reader/v2.pt`; the first one is kept as `v1.pt`). On the 96 new windows v2 gets 0.79 points fewer wrong than v1 (95% band 0.60 to 1.02) and 4.69 fewer than Windows' reader (95% band 3.88 to 5.56): **better**, by the rule written before training. By kind: older programs 0.27% and 0.57%, programs that follow display scaling 0.46%, WPF 0.15%, browser pages 0.42% and 0.14%. In `kept2`, Windows' reader is mostly charged for leaving out file paths and lines in very small print; ours is worst in Lucida Console 8 (3.5%). Results: `documentation/benchmarks/vision_{screen,photo}_v2_own.json`, `vision_{screen,photo}_v1_own_lines3.json`, `real_windows_fresh_v2.json`, `real_windows_kept2.json`.

| Mark | Needed | Result | |
|---|---|---|---|
| 1 Screens, reader in use | ≤ 3.0% | 0.12% | ✅ |
| 2 Screens, our own reader | ≤ 3.0% | 0.12% | ✅ |
| 3 Photo-like pages, reader in use | ≤ 10% | 0.33% | ✅ |
| 4 Speed, 1920 × 1080, reader in use | ≤ 3 s | 0.38 s | ✅ |
| 5 Objects | ≥ 70% | not built yet | ⏳ |
| 6 Program tests | all pass | 545 pass | ✅ |

What this does not show: the frozen tests and the new windows are drawn by programs on this laptop, with text written for the check, not photos or screens from daily use. An underscore at the bottom of a line is still sometimes lost ("my_file" read as "my file"), and a few text fields with small round corners lose their text (11 of 800 in a drawn check). Phase 11 is not done until mark 5.

## Known limits
- In the chat, ULTRON reads only the first 200 characters of a saved text file, because its model is small.
- The screens and photos in the tests are drawn by the computer. A try-out on real photos is reported separately and isn't part of the marks.
- English and the usual signs only; no Hindi or Odia.
- Our own reader may well not match Windows', which many people built over years. That is why both are kept.

### Naming objects: the photos and the frozen test (2026-12-24)
**Photos.** The user approved the download after seeing its size, source and licence. 21,895 photos were fetched (6.4 GB passed through, only copies of at most 256 pixels a side were kept): 2,000 of each thing for practice, up to 100 for choosing (55 books, 40 laptops, that is all there are), 100 for the test. Labels are Open Images' human-verified ones; a photo is used only when exactly one of the 10 things is marked as in it, and only when its listed licence is CC BY 2.0. Authors and pages are in `credits.jsonl` beside the photos. No photo is in git.

**The test is frozen** (`config/eval/vision_object_test_v1.json`, 1,000 photos with fingerprints), before any object model was written. Known before scoring, from looking at the *choosing* photos only: the labels are rough. Some say a thing is in the photo, not that it is what the photo mainly shows (a tiny person, a bag marked "book"), so even a person would not reach 100%. Practice photos that are near copies of a test or choosing photo are left out by the trainer (5 of 20,000); the test stays as it is. For 602 test photos the same photographer also has a practice photo.

**Fixed before training.** One network from random weights. Everything is chosen on the choosing photos. "Not sure" is said when the best guess is below a limit; the limit is the highest one that costs at most 2 points of right names on the choosing photos. The test is scored once, with that limit on. If it misses 70%, the network is not put into the Vision page.

**The network and its training.** 6.4 million parameters, a residual network with squeeze-and-excitation weights (`ultron/vision/objects/`), photos at 128 x 128. `scripts/train_objects.py`: 70 rounds through 19,995 practice photos, each time cropped, mirrored, tilted and recoloured differently, half the batches blended with other photos. About 3.7 hours at 0.62 s a step on 8 threads. A tiny run stopped halfway and gone on with ends with the same network as one that was not stopped (test). `scripts/evaluate_objects.py` scores the frozen test and refuses photos that are not the frozen ones.

### Result: naming objects passes (2026-12-24)
Trained in 2.8 hours from random weights. The choosing photos picked size 128 (79.3% right names) and "not sure" below 0.36. The frozen test was then scored once: **80.1% right names (70% needed), "not sure" 6.8%**, 85.9% right when it does give a name, 0.024 s a photo. File: `documentation/benchmarks/vision_objects_v1.json`.

| Thing | Right of 100 | Most often taken for |
|---|---|---|
| car | 96 | not sure 3 |
| cup | 96 | bottle 2, not sure 2 |
| cat | 89 | dog 7 |
| dog | 88 | cat 9 |
| laptop | 85 | not sure 5, person 4 |
| bicycle | 83 | person 11 |
| bottle | 75 | not sure 10, person 6 |
| book | 73 | chair 8, not sure 8 |
| chair | 68 | not sure 14, person 8 |
| person | 48 | not sure 20, car 8, dog 6 |

**What this does not show.** *Person* is weak: fewer than half are named right. Photos by a photographer who also has a practice photo do a little better (81.6% of 602) than the others (77.9% of 398), so 77.9% is the fairer guess for new photos. Every test photo shows one of the 10 things; a photo of anything else may still get one of the 10 names, and how often was not measured. It names the picture as a whole; it does not find where the thing is.

**On the Vision page.** *What is this?* names the picture already on show, only when pressed. The answer stands beside the button, never in the text box, and always lists the 10 things it knows. Found on the way: the page keeps pictures red-green-blue and the network was trained on blue-green-red, which changed the name of 43 of 299 choosing photos. The page now swaps them, and all 299 come out exactly as in the scoring (test).

| Mark | Needed | Result | |
|---|---|---|---|
| 1 Screens, reader in use | ≤ 3.0% | 0.12% | ✅ |
| 2 Screens, our own reader | ≤ 3.0% | 0.12% | ✅ |
| 3 Photo-like pages, reader in use | ≤ 10% | 0.33% | ✅ |
| 4 Speed, 1920 × 1080, reader in use | ≤ 3 s | 0.38 s | ✅ |
| 5 Objects | ≥ 70% | 80.1% | ✅ |
| 6 Program tests | all pass | 625 pass | ✅ |

**Phase 11 meets all its marks.** Still open, and not part of the marks: the try-out of the real camera with the user, and finding where in a picture a thing is.
