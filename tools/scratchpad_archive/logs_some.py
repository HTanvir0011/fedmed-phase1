"""kaggle_notebook.py logs for only the accounts named on the command line (the full listing takes 60 s per session).
Usage (from the repo, FEDMED_ACCOUNTS_FILE set): python logs_some.py <user> [user ...]"""
import sys

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

want, every = set(sys.argv[1:]), K.accounts
K.accounts = lambda: {u: t for u, t in every().items() if u in want}
K.show_logs(lines=int(__import__('os').environ.get('LOG_LINES', 25)))
