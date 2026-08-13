"""
this file use Faster-Whisper for transcribing voice to text which then feeded into LLM model
"""



from faster_whisper import WhisperModel


class VoiceTranscript:
    def __init__(self, model_size , device):
        self.model_size =model_size # can be "tiny", "base", "small", "medium", "large"
        self.device = device
        self.compute_type = "float16" if device == "cuda" else "int8"
        self.model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
    
    def transcribe(self, audio_path):
        segments, info = self.model.transcribe(audio_path)
        text = "".join([segment.text for segment in segments])

        print("====== TRANSCRIPT ======")
        print(text)
        print("========================")
        return text