import argparse
from rag.indexer import build_index
from rag.graph import ask

def main():
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Build/update the index")
    p_idx.add_argument("--config", default="config.yaml")

    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question", nargs="+")
    p_ask.add_argument("--config", default="config.yaml")

    args = p.parse_args()
    if args.cmd == "index":
        build_index(args.config)
    else:
        q = " ".join(args.question)
        print(ask(q, args.config))

if __name__ == "__main__":
    main()
