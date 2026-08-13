"""
this file uses LLM model to correct the transcription comming from faster-whisper 
"""

from src.core.llm_client import LLMClient



_SYSTEM_PROMPT = """
        You are an expert transcriptionist. Your task is to correct the transcription provided by the user. 
        The user will provide a transcription which may contain errors such as spelling mistakes, grammatical errors, or incorrect words. 
        Your goal is to correct the transcription and return the corrected transcription which will be related to Data Analysis Questions.

        1. Correct the spelling and grammar mistakes.
        2. Make the transcription more concise and clear.
        3. Make the transcription more related to Data Analysis Questions.

        Your output should be only the corrected transcription, no extra text. Be determinstic and stay at the scope of question with almost the same number of words. 

        For Example:

        Wrong Transcription:  "I want to do 10 products achieving internet profit."
        Right Transcription: "I want to analyze top 10 products based on their net profit."

        """



class TranscriptionCorrection:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client


    def correct(self, transcription: str) -> str:
        raw = self.llm.complete(
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": transcription}],
            max_tokens=len(transcription) +50,
            temperature=0.0,
        ).strip()

        print("====== CORRECTED TRANSCRIPTION ======")
        print(raw)
        print("=======================================")

        return raw
        

        