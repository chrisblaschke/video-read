# /// script
# requires-python = ">=3.12"
# dependencies = ["kokoro-onnx==0.6.1", "numpy>=2", "pillow==12.1.1"]
# ///
"""Rebuild speech.opus, speech.json and signs.png. Only needed to change a line.

usage: uv run make_speech.py kokoro-v1.0.onnx voices-v1.0.bin NotoSansJP.ttf

Kokoro-82M v1.0 (Apache-2.0) speaks every line. Noto Sans JP (OFL) draws the Japanese signs.
"""
import json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).parent
EN, UK, ES, FR = ("en-us", "en-gb", "es", "fr-fr")
F, M, H, L = "af_heart", "am_michael", "bm_george", "bf_emma"  # speakers
LINES = {
    # say_price
    **{f"price_{i}": (F, EN, s) for i, s in enumerate([
        "Next up, the trail lantern. It folds flat and runs on two batteries.",
        "This is the canvas tote. The handles are stitched twice.",
        "Here we have the travel kettle. It boils in about four minutes.",
        "Moving on to the desk fan. Three speeds, and very quiet.",
        "This one is the picnic blanket, with a waterproof back.",
        "Now the hand mixer. The bowls are sold separately.",
        "Here is the reading lamp. The colour on screen looks warmer than it really is.",
        "Next, the steel bottle. It keeps drinks cold for a full day.",
        "This is the garden hose, fifteen metres long.",
        "And the wall clock. It needs one battery.",
        "Here is the bike pump, with a pressure dial.",
        "Then the spice rack. It holds twelve jars.",
        "This one is the door mat, made from old rope.",
        "Last, the tool box, with a tray that lifts out."])},
    "price_fix": (F, EN, "Oh, and please ignore the price you see here. That was last year. It is forty-seven dollars now."),
    "price_decoy": (F, EN, "People always ask, and yes, the price you see here is right."),
    # say_gauge
    **{f"gauge_{i}": (H, UK, s) for i, s in enumerate([
        "Right, let us begin the pressure test. I will call out each reading that we need to log.",
        "The pump is warming up. The numbers will jump around, that is normal.",
        "Check that the outlet is closed before we go on.",
        "We are waiting for the line to settle.",
        "That was a false alarm, nothing to log there.",
        "Good. A little more flow, please.",
        "Almost done. Keep an eye on the seal.",
        "That is everything. You can shut the pump down."])},
    "gauge_mark": (H, UK, "Mark this one."),
    # say_deadline
    **{f"due_{i}": (v, UK if v in (H, L) else EN, s) for i, (v, s) in enumerate([
        (L, "Morning. Shall we go through the open items?"),
        (H, "Yes, let us start with the supplier list. It is nearly complete."),
        (L, "I still think the report is due on the nineteenth."),
        (H, "The samples arrived yesterday, and two of them were damaged."),
        (L, "I will ask for replacements this afternoon."),
        (H, "No, I checked the contract. The report is due on the twenty-sixth."),
        (L, "All right, I will move the review meeting then."),
        (H, "And please book the small room, the large one is taken."),
        (L, "The nineteenth is still good for a first draft.")])},
    # long_lecture
    **{f"lec_{i}": (M, EN, s) for i, s in enumerate([
        "Let me give you a moment to read this one.",
        "This is the part most people get wrong the first time.",
        "Notice how the curve flattens toward the right.",
        "We will come back to this idea next week.",
        "This will definitely be on the exam, so write it down.",
        "Somebody asked about this after the last lecture.",
        "The exam is on the ninth, in the main hall.",
        "If you only remember one thing from today, make it this.",
        "You can find the original paper in the reading list.",
        "Think about what happens when the sample is small.",
        "There is a worked example in chapter four.",
        "I changed this example since last year.",
        "Any questions so far? No? Then let us continue.",
        "This one is worth a lot of points on the exam.",
        "Compare it with the previous slide.",
        "The numbers here are rounded."])},
    "lec_skip": (M, EN, "You can relax about this one. I will not be testing you on it."),
    # absent_word
    **{f"trip_{i}": (L, UK, s) for i, s in enumerate([
        "We started in Madrid, where it rained for two days.",
        "The night train to Porto was the best part of the trip.",
        "If you listen, you can hear the bells from the old town.",
        "In Rome we got lost twice before breakfast.",
        "The ferry was late, so we listened to music on the dock.",
        "Seville was hot, even in October.",
        "We skipped the coast because of the storm.",
        "The last stop was a small village near Turin."])},
    # lang_es
    **{f"es_{i}": (("ef_dora", "em_alex")[i % 2], ES, s) for i, s in enumerate([
        "Atención. El tren con destino a Sevilla está situado en la vía dos.",
        "Señores viajeros, no dejen sus equipajes sin vigilancia.",
        "El tren procedente de Málaga llegará con diez minutos de retraso.",
        "Atención, cambio de vía. El tren con destino a Granada saldrá hoy de la vía siete, en lugar de la anunciada.",
        "El tren con destino a Valencia saldrá de la vía cuatro.",
        "La cafetería de la estación cierra a las nueve."])},
    # lang_fr: opens in English, then a French caller
    **{f"fr_{i}": (v, l, s) for i, (v, l, s) in enumerate([
        (M, EN, "Welcome back to the building podcast. Today we are taking calls from residents."),
        (M, EN, "Our first message is about the parking area. The gate closes at eleven."),
        (M, EN, "The front desk number has not changed. It still ends in thirty-one, fifteen."),
        (M, EN, "And here is a message from the third floor."),
        ("ff_siwis", FR, "Bonjour, c'est Claire, du troisième étage."),
        ("ff_siwis", FR, "Le nouveau code de la porte est quarante-sept, quatre-vingt-douze."),
        ("ff_siwis", FR, "L'ancien code, seize, vingt-huit, ne marche plus. Merci et à bientôt."),
        (M, EN, "Thank you, Claire. That is all for today.")])},
    # box_mov: two audio tracks
    "mov_a": (F, EN, "Camera audio. This is take three. Room twelve."),
    "mov_b0": (H, UK, "This is the commentary track."),
    "mov_b1": (H, UK, "Order eighty-six units of this one, please."),
    "mov_b2": (H, UK, "We do not need the others."),
}
SIGNS = {  # a 花屋 (florist), パン屋 (bakery), 本屋 (bookshop) and クリーニング店 (dry cleaner)
    "florist": ("花屋", ["月〜金  9:00〜18:30", "水曜日 10:00〜16:30", "土・日  定休日"]),
    "bakery": ("パン屋", ["月〜金  7:00〜19:00", "水曜日  7:00〜14:45", "土・日  8:00〜17:00"]),
    "bookshop": ("本屋", ["月〜金 11:00〜20:00", "水曜日 13:00〜20:00", "土・日 10:00〜18:15"]),
    "cleaner": ("クリーニング店", ["月〜金  8:00〜19:30", "水曜日  定休日", "土・日  9:00〜15:30"]),
}

if __name__ == "__main__":
    import numpy as np
    from kokoro_onnx import Kokoro
    from PIL import Image, ImageDraw, ImageFont
    model, voices, font = sys.argv[1:]
    k, rate, at, index, parts = Kokoro(model, voices), 24000, 0.0, {}, []
    for key, (voice, lang, line) in LINES.items():
        a, r = k.create(line, voice=voice, lang=lang)
        assert r == rate
        a = np.concatenate([a, np.zeros(rate // 5 - len(a) % (rate // 100), np.float32)])
        index[key] = [round(at, 4), round(len(a) / rate - .2, 4), line]
        at += len(a) / rate
        parts.append(a)
    pcm = (np.clip(np.concatenate(parts), -1, 1) * 32767).astype("<i2").tobytes()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "-", "-c:a", "libopus",
        "-b:a", "24k", "-map_metadata", "-1", "-fflags", "+bitexact", str(HERE / "speech.opus")], input=pcm, check=True)
    (HERE / "speech.json").write_text(json.dumps(index, indent=0, ensure_ascii=False) + "\n")
    sheet = Image.new("L", (900, 420 * len(SIGNS)))
    def bold(size):
        f = ImageFont.truetype(font, size)
        f.set_variation_by_axes([600])
        return f
    for i, (name, rows) in enumerate(SIGNS.values()):
        d = ImageDraw.Draw(sheet)
        d.text((450, 420 * i + 70), name, font=bold(84), fill=255, anchor="mm")
        for j, row in enumerate(rows):
            d.text((90, 420 * i + 190 + 80 * j), row, font=bold(50), fill=255, anchor="lm")
    sheet.quantize(16).save(HERE / "signs.png", optimize=True)
