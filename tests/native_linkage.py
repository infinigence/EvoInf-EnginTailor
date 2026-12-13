"""ELF linkage checks shared by the standalone CUDA operator tests."""

import subprocess

_FORBIDDEN = ("torch", "c10", "tvm_ffi", "tvm-ffi", "flashinfer", "sgl", "cublas",
              "cudnn", "nvrtc", "triton")


class NativeLinkageChecks:
    def test_dt_needed_is_torch_free(self):
        output = subprocess.check_output(["objdump", "-p", str(self.artifact)], text=True)
        needed = [line.split()[1] for line in output.splitlines() if "NEEDED" in line]
        self.assertTrue(needed, "no DT_NEEDED entries parsed")
        self.assertTrue(any("libcudart" in name for name in needed), needed)
        for name in needed:
            for forbidden in _FORBIDDEN:
                self.assertNotIn(forbidden, name.lower(), f"forbidden DT_NEEDED {name}")

    def test_undefined_symbols_are_torch_free(self):
        output = subprocess.check_output(["nm", "-D", "-u", str(self.artifact)], text=True).lower()
        for forbidden in _FORBIDDEN:
            self.assertNotIn(forbidden, output, f"forbidden undefined symbol referencing {forbidden}")
        self.assertIn("cudart", output)
