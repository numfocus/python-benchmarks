# Authors: Olivier Grisel
# License: MIT

from python_benchmarks import (
    run_benchmarks,
    build_report,
    parse_args,
)

if __name__ == "__main__":
    import sys

    options = parse_args(sys.argv[1:])

    bench_results = run_benchmarks(
        folders=options.folders,
        platforms=options.platforms,
    )

    build_report({'benchmark_results': bench_results})
