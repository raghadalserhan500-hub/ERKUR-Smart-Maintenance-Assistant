"""Optional speech-to-text and text-to-speech with graceful typed fallback."""
import html, io, json


def transcribe_wav(data):
    """Return (text, error). Uses Google's web recogniser, so internet is required."""
    try:
        import speech_recognition as sr
    except ImportError:
        return None, "SpeechRecognition is not installed (pip install -r requirements.txt). Please type your question."
    try:
        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(data)) as source:
            audio = recognizer.record(source)
        return recognizer.recognize_google(audio), None
    except Exception as ex:
        return None, f"Could not transcribe this recording ({type(ex).__name__}: {ex}). Please type your question."


def speech_html(text):
    """Browser read-aloud buttons. The text is passed as JSON, so quotes cannot break the script."""
    payload = json.dumps(str(text)).replace("<", "\\u003c")
    return f"""<button id="say">&#128266; Speak answer</button> <button id="halt">Stop</button>
<span id="note" style="font-family:sans-serif;color:#888"></span>
<style>button{{padding:9px 16px;border-radius:8px;border:0;background:#1b5870;color:#fff;cursor:pointer}}</style>
<script>
const text = {payload};
const ok = 'speechSynthesis' in window;
if (!ok) document.getElementById('note').textContent = 'This browser has no speech synthesis; read the text above.';
document.getElementById('say').onclick = () => {{
  if (!ok) return;
  speechSynthesis.cancel();
  (text.match(/[^.!?]+[.!?]*/g) || [text]).forEach(s => speechSynthesis.speak(new SpeechSynthesisUtterance(s)));
}};
document.getElementById('halt').onclick = () => ok && speechSynthesis.cancel();
</script>"""


def listen():
    """Console voice input; falls back to typing (needs pyaudio for a microphone)."""
    try:
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.Microphone() as src:
            audio = r.listen(src, timeout=5, phrase_time_limit=10)
        return r.recognize_google(audio)
    except Exception as e:
        print(f"[voice unavailable: {e}] -> typed fallback")
        return input("Type your question: ")


def speak(text):
    """Console speech output (needs pyttsx3). Returns False when unavailable."""
    try:
        import pyttsx3
        e = pyttsx3.init(); e.say(text); e.runAndWait()
        return True
    except Exception as e:
        print(f"[TTS unavailable: {e}]")
        return False
