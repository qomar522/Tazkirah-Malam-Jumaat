# Tazkirah Malam Jumaat — produksi video sinematik 9:16

Skrip ini menghasilkan suntingan akhir daripada empat klip asal (c1–c4, mengikut urutan rakaman).

```
python3 build.py <folder_klip> <folder_kerja> ../output/Tazkirah_Malam_Jumaat_9x16.mp4 [subtitles.json]
```

Keperluan: `ffmpeg`, Python 3 dengan `numpy scipy opencv-python-headless pillow`.

## Apa yang dilakukan
| Bahagian | Pelaksanaan |
|---|---|
| Potongan | `SEGS` dalam `build.py`: buang senyap di awal/akhir klip & jeda > 0.75 s |
| Framing | Selang-seli *wide* dan *close-up* (gaya 2 kamera) dengan *slow push-in* |
| Grade | `grade.txt` (warm, dark luxury) + vignette + film grain — tiada perubahan wajah |
| B-roll | Dijana prosedural (`gfx.py`): masjid waktu malam, lampu/tanglung masjid, langit malam & bulan |
| Tajuk | Animasi *tracking-in* Cinzel, garisan emas, bintang 8 bucu, bulan sabit, *shine sweep* |
| Penutup | Petikan (`quote.txt`, pilihan) kemudian identiti program |
| Audio | Highpass, denoise ringan, EQ, kompresor, -14 LUFS; muzik ambient disintesis (-26 dB di bawah suara); SFX halus |
| Subtitle | `subtitles.json` — perkataan dalam `*bintang*` diserlah emas |

## Format subtitles.json
Masa dalam saat **klip asal**:
```json
[{"clip": 1, "start": 0.10, "end": 2.40, "text": "Ayat penceramah dengan *kata penting*"}]
```
