import parallelproj

from projection import compute_backend, compute_backend_name


if __name__ == "__main__":
    print(f"parallelproj {getattr(parallelproj, '__version__', 'version unavailable')}")
    try:
        _, _, detail = compute_backend()
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(f"Reconstruction backend: {compute_backend_name()}")
    print(detail)
