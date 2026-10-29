# shortcut: visloc-rs lamaria_batch_ba.py shares state with forked Pool workers (Linux default); macOS defaults to spawn
import multiprocessing
multiprocessing.set_start_method("fork", force=True)
