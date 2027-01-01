"""Command line: python -m recall encode|decode|inspect"""
import argparse
import json
import sys


def main():
    p = argparse.ArgumentParser(prog="recall", description="Semantic codec for lecture recordings")
    s = p.add_subparsers(dest="cmd", required=True)
    e = s.add_parser("encode")
    e.add_argument("video"); e.add_argument("package")
    e.add_argument("--box", help="speaker box: x,y,w,h in pixels (found automatically if left out)")
    e.add_argument("--budget", type=int, required=True, help="maximum package size in bytes")
    e.add_argument("--method", default="semantic", choices=["semantic", "reconstruction", "uniform"])
    e.add_argument("--slide-quality", type=int, default=101, help="101 = lossless (default), 1-100 = lossy WebP")
    d = s.add_parser("decode")
    d.add_argument("package"); d.add_argument("video")
    i = s.add_parser("inspect")
    i.add_argument("package")
    a = p.parse_args()
    if a.cmd == "inspect":
        from .decode import load
        z, man = load(a.package)
        for f in z.infolist():
            print(f"{f.compress_size:>9} B  {f.filename}")
        print(json.dumps(man, indent=1, ensure_ascii=False))
        return
    from .face import Portrait
    if a.cmd == "encode":
        from .encode import BudgetTooSmall, analyse, pack
        from .layout import suggest_box
        box = [int(v) for v in a.box.split(",")] if a.box else suggest_box(a.video)[0]
        if box is None:
            sys.exit("No speaker found. Give the speaker box with --box x,y,w,h")
        try:
            data, log = pack(analyse(a.video, box, Portrait(),
                                     slide_quality=a.slide_quality), a.budget, a.method)
        except BudgetTooSmall as err:
            sys.exit(str(err))
        open(a.package, "wb").write(data)
        json.dump(log, open(a.package + ".log.json", "w"))
        print(json.dumps({k: log[k] for k in ("total", "minimum", "bytes", "checks", "timing")}, indent=1))
    else:
        from .decode import decode
        print(json.dumps(decode(a.package, a.video, Portrait())))


if __name__ == "__main__":
    main()
