"""Starts the retrieval evaluation as a script, with the calls to external models faked."""
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from ragas.dataset_schema import SingleTurnSample
from ragas.testset import Testset, TestsetGenerator
from ragas.testset.synthesizers.testset_schema import TestsetSample

from fakes import FakeEmbeddings

SCRIPT = Path(__file__).parents[1] / "src/boardgame_agents/evaluation/evaluate_rag.py"


@pytest.fixture
def evaluation(database, llm, monkeypatch, tmp_path):
    """Runs the script in an empty directory; returns what was generated from, scored and logged."""
    seen = SimpleNamespace(documents=None, scored=None, metrics={})

    def generate(self, documents, **kwargs):
        seen.documents = documents
        return Testset(samples=[
            TestsetSample(
                eval_sample=SingleTurnSample(user_input=question, reference=answer),
                synthesizer_name="fake",
            )
            for question, answer in [("Who moves the robber?", "Whoever rolls a 7."),
                                     ("How do I win?", "Reach 10 points.")]
        ])

    def score(dataset, **kwargs):
        seen.scored = list(dataset)
        scores = pd.DataFrame(
            {"context_precision": [0.25, 0.75], "context_recall": [1.0, 0.5]})
        return SimpleNamespace(to_pandas=lambda: scores)

    monkeypatch.setattr(TestsetGenerator, "generate_with_langchain_docs", generate)
    monkeypatch.setattr("ragas.evaluate", score)
    monkeypatch.setattr("mlflow.log_metric", seen.metrics.__setitem__)
    monkeypatch.setattr("langchain_huggingface.HuggingFaceEmbeddings", FakeEmbeddings)
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key")
    monkeypatch.chdir(tmp_path)
    # Imported afresh by the script, so that it picks up the fakes above.
    monkeypatch.delitem(
        sys.modules, "boardgame_agents.evaluation.generate_eval_data", raising=False)

    def run(*args):
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), *args])
        runpy.run_path(str(SCRIPT), run_name="__main__")
        return seen

    return run


def test_evaluation_runs_without_an_output_path(evaluation, query, tmp_path):
    seen = evaluation()

    chunks = {text for (text,) in query("SELECT document FROM langchain_pg_embedding")}
    assert {document.page_content for document in seen.documents} == chunks
    assert [(row["user_input"], row["reference"]) for row in seen.scored] == [
        ("Who moves the robber?", "Whoever rolls a 7."),
        ("How do I win?", "Reach 10 points."),
    ]
    for row in seen.scored:
        assert len(row["retrieved_contexts"]) == 2
        assert set(row["retrieved_contexts"]) <= chunks
    assert seen.metrics == {"mean_context_precision": 0.5, "mean_context_recall": 0.75}
    assert list(tmp_path.iterdir()) == []


def test_evaluation_writes_the_scores_to_a_given_output_path(evaluation, tmp_path):
    evaluation("scores.csv")

    scores = pd.read_csv(tmp_path / "scores.csv")
    assert scores["context_precision"].tolist() == [0.25, 0.75]
    assert scores["context_recall"].tolist() == [1.0, 0.5]


def test_evaluation_script_starts_from_any_directory_without_path_setup(tmp_path):
    env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert "outpath" in result.stdout
