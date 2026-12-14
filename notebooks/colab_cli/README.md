# Queue runner through the Colab CLI

Same job as `notebooks/colab_runner.ipynb`, without a browser tab (first used 2026-12-14).

    colab new -s big --gpu G4            # T4, L4, G4, H100, A100; add --high-mem where offered
    colab upload -s big <token file> /content/.hf    # Hugging Face token; q_start.py reads and deletes it
    colab exec -s big -f q_start.py      # starts queue_job.py detached, log in /content/run/queue.log
    colab exec -s big -f q_peek.py       # last log lines, GPU use (env N = number of lines)
    colab exec -s big -f q_tail.py       # follow the log until the queue ends
    colab stop -s big

The queue keeps running when the CLI disconnects. On Windows set `PYTHONIOENCODING=utf-8` and, in Git Bash,
`MSYS_NO_PATHCONV=1`. An allocation can fail with HTTP 503 (no capacity): ask again.
