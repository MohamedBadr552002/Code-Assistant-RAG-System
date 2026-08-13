"""
Intelligent Router.

After classification, this component determines which pipeline handles
the request:

    EXPLAIN_CODE   -> ExplainPipeline  (no RAG)
    GENERATE_CODE  -> GeneratePipeline (RAG + relevance check)
"""
from src.core.classifier import Intent
from src.pipelines.explain_pipeline import ExplainPipeline
from src.pipelines.generate_pipeline import GeneratePipeline


class Router:
    def __init__(self, explain_pipeline: ExplainPipeline, generate_pipeline: GeneratePipeline):
        self.explain_pipeline = explain_pipeline
        self.generate_pipeline = generate_pipeline

    def get_pipeline(self, intent: Intent):
        if intent == Intent.EXPLAIN_CODE:
            return self.explain_pipeline
        return self.generate_pipeline
