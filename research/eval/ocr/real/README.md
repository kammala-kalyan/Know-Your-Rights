# Real-world OCR test: what to do (about 1–1.5 hours)

You need: a printer, 2 or more different phones, and a scanner (or a scanner app such as
Google Drive scan / Adobe Scan / the office photocopier's scan-to-email).

## 1. Print
Print `print_pages.pdf` (16 pages, one Act page each) on ordinary A4 paper, single-sided.
Write the page ID (P01 … P16, in order) **on the back** of each sheet, not on the front.

## 2. Take the images
For **every** page make these six images (16 × 6 = 96 images). Use at least two different
phones and note which phone took which photo.

| Condition      | How                                                                          |
|----------------|------------------------------------------------------------------------------|
| `scan`         | flatbed scanner or office scan, 200–300 dpi                                  |
| `phone_flat`   | page flat on a table, good daylight, phone held straight above               |
| `phone_angle`  | handheld, phone tilted about 20–30°, as a hurried user would                 |
| `phone_lowlight` | evening room light, no flash, shadow of the phone allowed                  |
| `phone_folded` | fold the page in four, unfold it, photograph it with the creases            |
| `whatsapp`     | take a `phone_flat` photo, send it to yourself on WhatsApp, save the received copy |

Do not edit, crop or enhance the photos.

## 3. Name and copy the files
Name each file `<pageID>_<condition>_<phone>.jpg`, for example

```
P01_scan_office.jpg
P01_phone_flat_redmi.jpg
P01_phone_angle_iphone.jpg
P07_whatsapp_redmi.jpg
```

and put all of them in `research/eval/ocr/real/photos/`.

Optional: photos of other real documents (a printed legal notice, an FIR copy, a rent
agreement page) as `D01_phone_flat_redmi.jpg` with a typed transcript `gt/D01.txt`.
Remove personal details first.

## 4. Run (or ask Claude to run)
```
venv\Scripts\python.exe research\eval\ocr\real_ocr.py run
python research\eval\ocr\real_ocr.py score
```
The scores go to `research/eval/ocr/real_ocr_summary.json` (CER/WER) and
`research/eval/ocr/legal_fidelity_real.json` (section numbers, legal terms, wrong section labels).
