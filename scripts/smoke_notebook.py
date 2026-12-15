"""Run the notebook against synthetic data without touching course files."""

import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ipykernel.inprocess.manager import InProcessKernelManager
import nbformat


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data" / "synthetic_bank_churners.csv"
COURSE_GUARD = "len(raw) != 10_172"
SYNTHETIC_GUARD = "len(raw) != 8"
CHECKS = """
def check(condition, label):
    if not condition:
        raise AssertionError(label)

check(raw.shape == (8, 23), 'fixture shape')
check(raw['CLIENTNUM'].is_unique, 'fixture IDs')
check(len(model_cols) == 2 and not set(model_cols).intersection(df.columns),
      'classifier fields excluded')
check(wrong_limit.sum() == 1, 'one limit identified for repair')
check(limit_errors == ratio_errors == 0, 'financial identity checks after repair')
check(df.set_index('CLIENTNUM').at[900000001, 'Credit_Limit'] == 2000.0,
      'bad limit restored from balance and available credit')
check(staff.sum() == 1 and len(df) == 7 and 'Staff' not in set(df['Card_Category']),
      'Staff excluded')
check(checks.eq(0).all(), 'remaining data-quality checks')
check(df['churn'].sum() == 3 and abs(df['churn'].mean() - 3 / 7) < 1e-12,
      'churn count and denominator')
check(df['Total_Trans_Amt'].sum() == 4200 and df['historical_turnover_attrited'].sum() == 1000,
      'total and historical turnover attributed to churn')
check(set(segment['CLIENTNUM']) == {900000001, 900000002, 900000007}
      and segment['churn'].sum() == 2, 'risk segment including threshold equality')
check(len(outside) == 4 and outside['churn'].sum() == 1, 'outside segment')
check(target['CLIENTNUM'].tolist() == [900000002] and target['Total_Trans_Amt'].sum() == 400,
      'non-churned pilot candidate')
"""


def build_synthetic_notebook():
    notebook = nbformat.read(ROOT / "analysis.ipynb", as_version=4)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if len(code) != 17:
        raise RuntimeError("Unexpected notebook code layout; review the smoke test.")
    load_cells = [cell for cell in code if COURSE_GUARD in cell.source]
    if len(load_cells) != 1 or load_cells[0].source.count(COURSE_GUARD) != 1:
        raise RuntimeError("Notebook's course-dataset guard changed; review the smoke test.")
    load_cells[0].source = load_cells[0].source.replace(COURSE_GUARD, SYNTHETIC_GUARD)
    for cell in code:
        cell.outputs = []
        cell.execution_count = None
    notebook.cells = [
        nbformat.v4.new_markdown_cell(
            "# Synthetic smoke test only\n\n"
            "Fictional records. This is not the submitted analysis or a reproduction "
            "of the course results."
        ),
        *code,
        nbformat.v4.new_code_cell(CHECKS),
    ]
    return notebook


def execute_cells(notebook, workdir):
    previous_dir = Path.cwd()
    manager = InProcessKernelManager()
    os.chdir(workdir)
    try:
        manager.start_kernel()
        client = manager.client()
        client.start_channels()
        try:
            plots = 0
            cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
            for number, source in enumerate(["%matplotlib inline", *cells]):
                message_id = client.execute(source, allow_stdin=False)
                reply = client.get_shell_msg(timeout=10)["content"]
                if reply["status"] != "ok":
                    error = "\n".join(reply.get("traceback", [])) or str(reply)
                    raise RuntimeError(f"Synthetic notebook cell {number} failed:\n{error}")
                while True:
                    event = client.get_iopub_msg(timeout=10)
                    if event.get("parent_header", {}).get("msg_id") != message_id:
                        continue
                    kind, content = event["msg_type"], event["content"]
                    if kind in {"display_data", "execute_result"} and "image/png" in content.get("data", {}):
                        plots += 1
                    if kind == "status" and content["execution_state"] == "idle":
                        break
        finally:
            client.stop_channels()
    finally:
        manager.shutdown_kernel()
        os.chdir(previous_dir)
    return plots


def main():
    with TemporaryDirectory(prefix="churn-synthetic-") as folder:
        workdir = Path(folder)
        (workdir / "data").mkdir()
        shutil.copyfile(FIXTURE, workdir / "data" / "BankChurners.csv")
        plots = execute_cells(build_synthetic_notebook(), workdir)
        if plots != 6:
            raise AssertionError(f"Expected 6 inline plots, got {plots}.")
    print("Synthetic smoke test passed: 17 notebook cells, 6 plots, 13 checks.")
    print("Synthetic data only. Historical course results were not reproduced.")


if __name__ == "__main__":
    main()
