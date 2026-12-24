# Phase 10 plan: voice

Written 2026-12-09, before any Phase 10 code was built, trained or scored.

**Goal:** you can talk to ULTRON and it talks back, on this laptop, with nothing sent online. You can say "Hey ULTRON" to wake it, or press a button to talk.

## Decision D4 (speech part)
The user chose Phase 10 with Whisper-family speech-to-text and Piper text-to-speech on 2026-12-09. These models only turn sound into words and words into sound. They never choose what ULTRON says; ULTRON's own model still does all the thinking. OCR for Phase 11 is still open.

| Part | What | License | Where |
|---|---|---|---|
| Speech to text | faster-whisper 1.2.1 (CTranslate2), Whisper `.en` models from `Systran/faster-whisper-*` | MIT (code and weights) | runs inside ULTRON |
| Text to speech | Piper 1.9.0 (`piper-tts`) | GPL-3.0-or-later | **its own environment** `C:/ULTRON_DATA/envs/piper`, run as a separate program, never imported |
| ULTRON's voice | `en_US-norman-medium` (LibriVox recordings, public domain) or `en_US-joe-medium` (CC0), whichever is clearer on the dev sentences | public domain / CC0 | `C:/ULTRON_DATA/voices` |
| Wake word "Hey ULTRON" | **our own model, trained from random weights** (log-mel features and a small CNN, our code) | ours | |
| Wake word practice voices | `en_US-libritts_r-medium` (904 speakers, CC BY 4.0), `en_US-arctic-medium` (CMU speakers only, CMU license) | as listed | practice and test only |
| Test speech | LibriSpeech dev-clean and test-clean (CC BY 4.0), MD5 checked | CC BY 4.0 | `C:/ULTRON_DATA/datasets/librispeech` |
| Fallback voice | Windows' own voices (SAPI) | part of Windows | |

All four Piper voices were checked against the SHA-256 listed by Hugging Face. Voices whose training data forbid commercial use (ryan, hfc_male, l2arctic, alan) or have unclear terms (lessac, amy) are not used.

## Parts
- **Microphone** (`ultron/voice/microphone.py`, sounddevice): 16 kHz mono. Our own end-of-speech detection: speech starts when the level rises above the room's noise, and ends after 0.8 s of quiet (30 s at most).
- **Speech to text** (`ultron/voice/speech_to_text/`): faster-whisper on the CPU, int8. The model size is picked on LibriSpeech **dev-clean** only: the smallest of tiny.en, base.en and small.en with a word error rate at most 5% there and a real-time factor at most 0.3. Our own text normaliser for scoring (lower case, no punctuation, numbers as words).
- **Text to speech** (`ultron/voice/text_to_speech/`): replies are cut into sentences, and each sentence is spoken as soon as it is ready. Piper runs as a separate process; if it is missing, Windows' voice is used.
- **Wake word** (`ultron/voice/wake_word/`): about 1.5 s windows, checked every 0.1 s, on the CPU. Trained on "Hey ULTRON" said by about 700 of the 904 libritts_r speakers, with noise, loudness, speed and echo changes. It also learns what not to wake on: LibriSpeech dev-clean speech, silence, noise, and near misses ("Hey Ultra", "Altron", "electron", "neutron", "hey you there", "Ultra Ron"). No recordings of the user exist, so it has never heard a real person say "Hey ULTRON"; recording a few would make it better (later, only if the user wants).
- **Window:** a microphone button (press to talk), a "Listen for Hey ULTRON" switch, a red dot whenever the microphone is on, and a "Speak replies" switch. What ULTRON heard waits in the message box for 5 seconds before it is sent, so you can put a misheard word right (since 2026-12-15; before that it was sent at once).

## Rules that do not depend on the model
- **The microphone is off until you turn it on.** Both the talk button and the wake-word switch start off, every time ULTRON starts. The red dot shows whenever sound is being read.
- **Sound is never saved.** Audio stays in memory and is thrown away after it is turned into text. Only the text goes into the chat, like typed text. The one exception is a script the user runs on purpose, `scripts/record_my_voice.py`, which records their "Hey ULTRON"s for training the wake word on their own voice; it says when the microphone is on, keeps the files in `C:/ULTRON_DATA/datasets/my_voice/` (never in git), and `--delete` removes them all.
- **Your voice never approves anything.** "Allow once" and "Don't allow" are buttons only. Saying "yes" is just a message; it cannot approve a delete, an install, a command or anything else that asks.
- **ULTRON doesn't hear itself.** The microphone is ignored while ULTRON is speaking, and for 0.3 s after.
- **Stop at any time.** A stop button (and Esc) silences ULTRON at once.
- **Nothing online.** Models are downloaded once at setup; after that, voice works with the network off.

## How it will be checked
Program tests (pytest) for each part and each rule above. Then frozen tests, written before any score:
- `config/eval/voice_stt_test_v1.json`: 300 test-clean recordings, picked by a fixed seed.
- `config/eval/voice_tts_test_v1.json`: 100 sentences in ULTRON's style (numbers, names, times, file names), written now.
- `config/eval/wake_word_test_v1.json`: "Hey ULTRON" by voices the wake word never practised with: the ~200 held-out libritts_r speakers, the 7 CMU arctic speakers, and the 5 Windows voices (David, Zira, Mark, and the Indian English voices Heera and Ravi), at fixed noise levels. False wakes are counted over all 5.4 hours of test-clean.

## Pass mark
**Phase 10 is done only if all of these hold:**
1. Speech to text: word error rate at most 6.0% on the 300 test-clean recordings.
2. Speech to text speed: median real-time factor at most 0.5 (transcribing 10 s of speech takes at most 5 s).
3. ULTRON's voice: when its spoken test sentences are transcribed again, word error rate at most 8%.
4. ULTRON's voice speed: median time to the first sound at most 1.0 s.
5. Wake word: wakes on at least 90% of the held-out "Hey ULTRON"s, and at most 1 false wake per hour of test-clean speech.
6. Spoken commands: agent test v1 commands spoken by Windows' David voice, transcribed, and run with the chat model in use (v5) score at most 5 points below the same commands typed (v5 typed: 65.9%, so at least 60.9%).
7. All program tests for the rules above pass.

The near-miss phrases, said by held-out voices, are reported but not part of the mark.

## Choices made on dev data (2026-12-09, before any frozen test was scored)
- **Speech model: base.en.** On 200 LibriSpeech dev-clean recordings: tiny.en 5.05% WER (misses the 5% rule), base.en 4.08% at a median real-time factor of 0.13, small.en 2.81% but 0.47 (misses the 0.3 rule; measured while other work was running). `documentation/benchmarks/stt_dev_pick.json`.
- **ULTRON's voice: joe** (CC0). On 30 dev sentences written down again by base.en: joe 4.86% WER, norman 9.73%. `documentation/benchmarks/voice_dev_pick.json`.
- **Wake word practice:** 704 libritts_r speakers × 8 phrases (3 wake, 5 other), made with `scripts/make_wake_data.py`.

## Result (2026-12-10)
**Phase 10 meets 6 of its 7 marks. Mark 6 (spoken commands) is missed, so by its own rule Phase 10 is not done.** Voice works in the window (press to talk, speak replies); the misses are in what a spoken request loses on the way.

| # | Mark | Needed | Result | |
|---|---|---|---|---|
| 1 | Speech to text, word error rate, 300 test-clean recordings | ≤ 6.0% | **3.91%** (186 of 300 exactly right) | met |
| 2 | Speech to text, median real-time factor | ≤ 0.5 | **0.124** | met |
| 3 | ULTRON's voice (joe), 100 sentences written down again | ≤ 8% | **5.25%** | met |
| 4 | ULTRON's voice, median time to first sound | ≤ 1.0 s | **0.142 s** | met |
| 5 | Wake word: held-out "Hey ULTRON"s / false wakes on 5.4 h of test-clean | ≥ 90% / ≤ 1 per hour | **95.6%** (637 of 666) / **0.19** (1 in 5.4 h) | met, see below |
| 6 | Agent test v1 spoken by Windows' David, run with v5 | ≥ typed − 5 = 60.9% | **47.6%**; with transcript tidying **50.0%** (typed 65.9%) | **missed** |
| 7 | All program tests | pass | **449 passed** | met |

Results: `documentation/benchmarks/voice_stt_v1.json`, `voice_tts_v1.json`, `voice_wake_v1.json`, `agent_v1_chat_v5_typed_phase10.json`, `agent_v1_chat_v5_spoken.json`, `agent_v1_chat_v5_spoken_tidied.json`, `wake_word_train.json`.

**Wake word, in detail.** Our own CNN (130,307 parameters, 6,000 steps from random weights, model SHA-256 `24440d2e…`, threshold 0.5). The first scoring said 92.8%, but it measured "woke within 1 s" from the end of the *file*; Windows voices leave about 0.8 s of silence after the words, so a correct wake 0.25 s after "Hey ULTRON" was counted as a miss. The scorer now measures from the end of the words; the first result is kept as `voice_wake_v1_scorer_bug.json`. By voice:

| Voices | Woke |
|---|---|
| 200 held-out libritts_r speakers (Piper, the engine it practised with) | 600 of 600 |
| 7 CMU arctic speakers (Piper) | 18 of 21 |
| Windows David, Zira | 9 of 9 each |
| Windows Mark | 0 of 9 |
| **Windows Heera, Ravi (Indian English)** | **1 of 18** |

So the 95.6% is mostly Piper voices. On a different engine it woke 19 times out of 45, and almost never for the Indian English voices. **It may well not wake for the user's own voice.** Near misses (reported only): "Hey Altron" woke it 74%, "Electron" 21%, "Hey Ultra" 12%, the rest 0–10%. Next step: practise on recordings of real people saying "Hey ULTRON", above all the user's own (a few dozen would do), and on more voice engines. Until then the Talk button is the reliable way in. (Done on 2026-12-17: see wake word v3 below.)

**Spoken commands, in detail.** With David's voice, 123 of 258 requests were written down exactly as typed. Many requests made of everyday words scored the same spoken as typed (checking the computer 15 = 15, folders 12 = 12, "something it can't do" 20 = 20), but not all: open an app fell from 16 to 12 of 20. The losses are where the test uses exact made-up words: file names ("zakozol.txt" heard as "Inzakosal.text"), task text (add a task 19 → 14 of 20), and code ("print('castle'[::-1])" can't be said aloud): write a file 21 → 7, run code 8 → 0, finish a task 15 → 8, two steps 25 → 16. Transcript tidying (`ultron/voice/tidy.py`: "notes dot text" / "Notes.Text" → "notes.txt", "Ultron" → "ULTRON") was worked out on 400 spoken *practice* requests (`scripts/spoken_dev.py`; exact matches 67 → 87) and then the frozen test was scored once more: 162 of 258 written exactly, 50.0%. Still missed. A possible next step is to show what was heard in the message box for a moment, so the user can fix a misheard word before it is sent.

### Mark 6 again, with chat v8 (2026-12-15): missed
v8 is the chat model in use now, so the mark was measured once more with it: same frozen test, same voice, same tidying. v8 scores 76.0% typed, so at least 71.0% was needed.

| Chat model | Typed | Needed | Spoken | |
|---|---|---|---|---|
| v5, no tidying (2026-12-10) | 65.9% | 60.9% | 47.6% | missed |
| v5, with tidying (2026-12-10) | 65.9% | 60.9% | 50.0% | missed |
| **v8, with tidying (2026-12-15)** | **76.0%** | **71.0%** | **55.7%** (165 of 296) | **missed by 15.3 points** |

A better chat model raises the spoken score but doesn't close the gap, because the loss is in the hearing. 162 of the 258 different requests were written down exactly as typed, as before. On the test items where the words came through exactly (192 of 296), v8 scored 143 spoken and 144 typed. On the 104 misheard ones it scored 22 spoken and 81 typed. The drops are where exact made-up words matter: write a file 28 → 15 of 30, delete a file 14 → 3 of 20, two steps 30 → 19 of 40, run code 9 → 0 of 10, finish a task 14 → 7 of 15, add a task 17 → 12 of 20. Result: `documentation/benchmarks/agent_v1_chat_v8_spoken.json`.

**What was done about it.** What ULTRON heard now waits in the message box for 5 seconds before it is sent. Typing or clicking in the box stops the countdown, so a misheard word can be put right; Enter sends it at once, Esc drops it, and saying it again replaces it. Text you typed yourself is never replaced or sent for you. Your voice still cannot approve anything: a permission question is answered only by its buttons. The frozen test has nobody at the keyboard to correct a word, so this changes nothing in the score, and **mark 6 stays missed**. How much it helps in real use has not been measured.

## Wake word v2 (written 2026-12-11, before its data was made)
v1 learned "Hey ULTRON" as Piper's libritts_r voices say it: 600 of 600 on held-out libritts_r speakers, but 19 of 45 on Windows' voices and 1 of 18 on the Indian English ones. v2 tries to learn the words, not one voice model:
- **More voices:** besides the 704 libritts_r practice speakers, 10 more Piper voices with licenses that allow any use (`scripts/get_wake_voices.py`): vctk (109 speakers, many accents), aru (12), alba, cori, northern English male, southern English female, john, bryce, kristin, kathleen, plus norman and joe; single-speaker voices said at several speeds.
- **More varied sound:** random tone (bass/treble tilt) and band limits like cheap microphones and phones, on every practice clip.
- Same network, same steps, same threshold rule; still from random weights. None of the test's voices (Windows, CMU arctic, held-out libritts_r) is used.

**v2 replaces v1 only if, on the same frozen test (`wake_word_test_v1.json`):** mark 5 still holds (≥ 90% overall, ≤ 1 false wake per hour), **and** it wakes on at least 30 of the 45 Windows clips (v1: 19), **and** on more of the 18 Indian English clips than v1 (1). Otherwise v1 stays.

### Wake word v2 result (2026-12-11): missed, v1 stays
Trained on 2,754 "Hey ULTRON" clips from 918 voice runs (v1: 1,812 from 604), with varied tone; threshold 0.5 by the same rule. On the frozen test: 95.5% overall (v1 95.6%), **false wakes 0.74 per hour (v1 0.19)**, **Windows voices 18 of 45 (v1 19; target ≥ 30)**, **Indian English 0 of 18 (v1 1)**. David and Zira 9 of 9 again, Mark and the Indian English voices 0 again. More Piper voices and tone changes did not teach it the words in other engines' voices; they made it a little more trigger-happy. Result: `documentation/benchmarks/voice_wake_v1_model_v2.json`. The next try is real recordings of the user (`scripts/record_my_voice.py`), which no synthetic voice can stand in for.

## Wake word v3: the user's own voice (target written 2026-12-17, before any usable recording existed)
The recordings of 2026-12-11 are cut off: a bug in the recording tool (fixed since) started each take before the microphone did. None of them is used. New ones are needed.

**Before training:** `scripts/check_my_voice.py` lists every take's length, whether it is cut off, what the speech model hears, and whether v1 wakes on it. Takes that don't hold the whole phrase are left out.

**Recipe:** exactly v1's (same 604 practice voices, network, 6,000 steps and threshold rule, from random weights), plus the user's own practice takes. v2's extra voices and tone changes are left out, because they didn't help. `scripts/train_wake_word.py --libritts-only --my-voice --out C:/ULTRON_DATA/models/wake_word_v3/best.pt`, about 2 hours; it saves every 250 steps and the same command goes on after a shutdown.

A full set is 30 "Hey ULTRON"s and 12 sentences; every fourth one is kept back (7 and 3) and never practised on. **v3 replaces v1 only if all of these hold:**
1. It wakes on at least 6 of the 7 kept-back "Hey ULTRON"s (at least 85% if takes are missing).
2. It wakes on more of them than v1 does.
3. It wakes on none of the kept-back sentences.
4. On the frozen test (`wake_word_test_v1.json`), mark 5 still holds: at least 90%, and at most 1 false wake per hour.

If v1 already wakes on at least 6 of the 7, v1 stays and v3 is not trained. Seven takes from one sitting are a small sample: they show whether it works for this voice in this room, not a precise rate.

**The recordings (2026-12-17, checked before training).** 30 "Hey ULTRON"s and 12 sentences, all in one sitting. Three practice takes don't hold the whole phrase and are left out: 04 (the start is missing), 10 and 16 (fragments). That leaves 20 practice and all 7 kept-back "Hey ULTRON"s, and 9 practice and 3 kept-back sentences. **v1 woke on 0 of the 30**, and on none of the 12 sentences. This is not a loudness or noise problem: on the practice takes v1 is never more than 5% sure, at any level or with noise added, while it is fully sure on its own practice voices. So v3 is trained.

### Wake word v3 result (2026-12-17, frozen test scored 2026-12-18): all four met, v3 replaces v1
Trained from random weights for 6,000 steps (87 minutes) on v1's practice voices plus the user's 20 "Hey ULTRON"s and 9 sentences. The threshold came out at 0.93 by the same rule (v1: 0.5). Model SHA-256 `ef0a1ea9…`.

| # | Target | Needed | v1 | v3 | |
|---|---|---|---|---|---|
| 1 | The user's kept-back "Hey ULTRON"s | ≥ 6 of 7 | 0 of 7 | **7 of 7** | met |
| 2 | More of them than v1 | > 0 | | **7** | met |
| 3 | Wakes on the user's 3 kept-back sentences | 0 | 0 | **0** | met |
| 4 | Frozen test: woke / false wakes per hour | ≥ 90% / ≤ 1 | 95.6% / 0.19 | **94.3%** (628 of 666) / **0.19** (1 in 5.4 h) | met |

**What it doesn't do.** It learned this user's voice, not Indian English voices in general: Windows' Heera and Ravi still wake it 0 of 18 (v1: 1), and Mark 0 of 9. The CMU arctic voices fell from 18 to 12 of 21. Near misses wake it less often than v1: "Hey Altron" 62% (v1 74%), "Electron" 10% (21%), "Hey Ultra" 5% (12%). The user's recordings are one sitting, one room and one microphone, and only 7 takes were kept back, so day-to-day use may be worse. It has not been tried live in the window yet.

The first run of the frozen test was stopped by a 10-minute limit after both scores were printed, while it was saying the near-miss phrases. The full run gave the same two scores. Results: `documentation/benchmarks/voice_wake_v1_model_v3.json`, `wake_word_my_voice.json` (totals only; no recordings or transcripts are in git), `wake_word_v3_train.json`. v1 is kept as `C:/ULTRON_DATA/models/wake_word/v1.pt`.

## Known limits
- Except for the wake word (v3), everything is measured on recorded audiobooks and computer voices, not on the user's own voice and microphone. In the user's 12 recorded sentences, the speech model misheard some words ("Notepad" as "note card").
- English only. Whisper `.en` models don't understand Hindi or Odia; the multilingual models are larger and slower.
- The chat model is still the weak part: hearing a command right does not make v5 understand it.

### Mark 6, third try: names on the computer (2026-12-24): missed
Most spoken losses are made-up names (file names, to-dos) that no speech model can guess from sound. Since 2026-12-24 the speech model is given the names that are really on the computer when it listens: the files and folders in ULTRON's folder, its projects, the open to-dos and the programs it knows, written as a sentence (`ultron/voice/names.py`). Afterwards a word that is nearly such a name, and not an ordinary word, is replaced by it. Worked out on spoken *practice* requests only (120 a voice, the frozen test never used for it):

| Practice requests | Plain | With names |
|---|---|---|
| David: written exactly as typed | 60 of 120 | 68 |
| David: names of things on the computer heard right | 72 of 90 | 85 |
| Ravi: written exactly as typed | 49 of 120 | 68 |
| Ravi: names heard right | 62 of 90 | 85 |

On the frozen test (David's voice, chat v8, `agent_v1_chat_v8_spoken_names.json`): **56.8%** (before: 55.7%; typed 76.0%; needed 71.0%). It helps where the thing named is there (ticking off a to-do: 7 to 13 of 15), but most of the test's spoken losses are names of new files, which can't be known beforehand, numbers read out, and code read aloud. Reading the misses showed a bug in the correction step: with a program called Camera on the list, "camera.txt" lost its ending, and "street.txt" became "store". It is fixed, with tests, and on the practice requests the fixed version changes nothing for the worse. The frozen test was not scored again: its misses have now been read, so a new score would be partly tuned to it. Mark 6 stays missed.

### Mark 6, fourth try: tidying sums, code and file endings (2026-12-24): missed
A new dev check, `scripts/spoken_agent_dev.py`, runs spoken *practice* requests (12 of each of the 18 kinds, David and Ravi) through the hearing and the chat model in use (v8), both typed and heard. A request right typed and wrong heard was lost in the hearing. David lost 35 of 216 and Ravi 47. The largest part was code read aloud (9 each: "print(52 + 14)" came out as "print, 52 plus 14."). Then sums in words ("64 slash 4"; in Ravi's voice, "8 lacks 52554" for 852554), endings said as letters ("ruler TXT"), a command word run into a file name ("openschool.txt"), sound-alike to-dos ("right about zebra"), "versus code" for vs code, "disc" for disk, and a colon heard as a comma. Made-up names of new files, folders and to-dos ("dogol", "cijas") were the rest, and they can't be put right from sound.

`ultron/voice/tidy.py` now puts back what it safely can: sums in signs, lakhs and thousands as digits, simple code shapes (a sum, `max`, `min`, `sum`, `len`, `.upper()`, a bare name) when the request is about running code, endings said as letters (never after a small word such as "the"), a command word split off, "disk", "vs code" and the colon after a file name when something is being written. `ultron/voice/names.py` now also puts right a run of words that is nearly a to-do or a program of more than one word that is there ("tick off right about zebra" -> "write about zebra"), but not "read about zebra". Each has tests.

| Spoken practice requests | Before | After |
|---|---|---|
| The 216 the rules were made on, David / Ravi (typed 211) | 176 / 164 | 192 / 181 |
| 270 fresh ones no rule was made on, David / Ravi (typed 269) | 217 / 211 | 227 / 220, none worse |

On the frozen test (David, chat v8, `agent_v1_chat_v8_spoken_tidy2.json`): **62.2%** (before 56.8%; typed 76.0%; needed 71.0%). Code went from 0 to 7 of 10 and two-step requests from 17 to 22 of 40. **Be careful with this number:** the frozen test's misses had been read before (third try), and the kinds of mistake fixed here were first seen there, although every rule was made and checked on practice requests only. The fair measure of these rules is the fresh practice row above. Mark 6 stays missed. What is left is mostly the names of new files and to-dos (writing a file 14 of 30 spoken against 28 typed; deleting 5 against 14; adding a task 11 against 17), which only a better ear for unknown words, or the user seeing what was heard (the 5-second box), can help.
