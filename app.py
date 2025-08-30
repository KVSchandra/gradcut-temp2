import streamlit as st
import pandas as pd
import os
import zipfile
import fasttext
from phonemizer import phonemize
from gtts import gTTS
from pydub import AudioSegment

ft_model = fasttext.load_model("lid.176.bin")

LANG_MAP = {
    "en": ("en-us", "en"),
    "es": ("es", "es"),
    "it": ("it", "it"),
    "fr": ("fr-fr", "fr"),
    "de": ("de", "de"),
    "pt": ("pt", "pt"),
    "nl": ("nl", "nl"),
    "ru": ("ru", "ru"),
    "zh": ("zh", "zh-CN"),
    "zh-tw": ("zh", "zh-TW"),
    "ja": ("ja", "ja"),
    "ko": ("ko", "ko"),
    "ar": ("ar", "ar"),
    "hi": ("hi", "hi"),
    "bn": ("bn", "bn"),
    "tr": ("tr", "tr"),
    "pl": ("pl", "pl"),
    "sv": ("sv", "sv"),
    "fi": ("fi", "fi"),
    "cs": ("cs", "cs"),
    "el": ("el", "el"),
    "th": ("th", "th"),
    "vi": ("vi", "vi")
}

SUPPORTED_GTTs_LANGS = set([
    "af","ar","bn","bs","ca","cs","cy","da","de","el","en","en-au","en-uk","en-us",
    "es","es-es","es-us","et","fi","fr","fr-ca","gu","hi","hr","hu","id","is","it",
    "iw","ja","jw","km","kn","ko","la","lv","mk","ml","mr","my","ne","nl","no","pl",
    "pt","pt-br","pt-pt","ro","ru","si","sk","sq","sr","su","sv","sw","ta","te","th",
    "tl","tr","uk","ur","vi","zh-cn","zh-tw"
])

st.title("Multilingual Name Pronunciation Generator")
st.write("Upload an Excel file and choose the column that contains names.")

uploaded_file = st.file_uploader("Upload Excel File", type=["xlsx"])

if uploaded_file:
    df = pd.read_excel(uploaded_file)

    st.write("Available columns:", list(df.columns))
    name_column = st.selectbox("Select the column with names:", df.columns)

    if st.button("Start Processing"):
        output_audio_folder = "audio_outputs"
        os.makedirs(output_audio_folder, exist_ok=True)
        output_text_file = "pronunciations.txt"
        ipa_lines = []

        for idx, row in df.iterrows():
            name = str(row[name_column]).strip()
            if not name or name.lower() == "nan":
                continue
            try:
                pred = ft_model.predict(name.replace(" ", "_"))
                lang_detected = pred[0][0].replace("__label__", "")
            except:
                lang_detected = "en"

            phoneme_lang, tts_lang = LANG_MAP.get(lang_detected, ("en-us", "en"))

            if tts_lang not in SUPPORTED_GTTs_LANGS:
                tts_lang = "en"

            try:
                ipa = phonemize(name, language=phoneme_lang, strip=True, njobs=1)
            except:
                ipa = "[IPA unavailable]"
            ipa_lines.append(f"{name} ({tts_lang}): {ipa}")

            try:
                temp_mp3 = os.path.join(output_audio_folder, f"{name.replace(' ', '_')}.mp3")
                wav_path = os.path.join(output_audio_folder, f"{name.replace(' ', '_')}.wav")

                tts = gTTS(text=name, lang=tts_lang)
                tts.save(temp_mp3)

                sound = AudioSegment.from_mp3(temp_mp3)
                sound.export(wav_path, format="wav")

                os.remove(temp_mp3)

            except Exception as e:
                st.warning(f"Error generating audio for {name}: {e}")

        zip_file = "audio_outputs.zip"
        with zipfile.ZipFile(zip_file, "w") as zf:
            for file in os.listdir(output_audio_folder):
                zf.write(os.path.join(output_audio_folder, file), arcname=file)

        st.success("Processing complete!")
        st.download_button("Download IPA (TXT)", data=open(output_text_file, "r", encoding="utf-8").read(), file_name="pronunciations.txt")
        st.download_button("Download All Audio (ZIP)", data=open(zip_file, "rb"), file_name="audio_outputs.zip")
