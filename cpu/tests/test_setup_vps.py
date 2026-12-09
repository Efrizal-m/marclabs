"""Uji logika setup_vps.sh: LOW_MEMORY=1 otomatis untuk .env BARU di mesin RAM fisik < 7,5 GB, dan keputusan swap.

Fungsi bash ``setup_env_and_data`` dan ``setup_swap`` dijalankan sungguhan (script di-source, ``main`` tidak jalan)
dengan /proc/meminfo palsu lewat variabel ``MEMINFO_FILE``; untuk swap, perintah yang mengubah sistem (membuat file
swap, fstab, sysctl) diganti fungsi palsu yang hanya mencetak. Tanpa root, tanpa mengubah sistem.
Butuh Linux, bash, dan python3.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CPU_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CPU_DIR))

import client_local  # noqa: E402 - parser .env yang sama dengan server

SCRIPT = CPU_DIR / "setup_vps.sh"
BASH = shutil.which("bash")
PYTHON3 = shutil.which("python3")

# $1 = setup_vps.sh, $2 = meminfo palsu, $3 = folder aplikasi sementara. as_user tanpa runuser (bukan root).
HARNESS = r"""
source "$1"
set +e +u
trap - ERR
MEMINFO_FILE=$2
APP_DIR=$3
ENV_FILE=$APP_DIR/.env
APP_USER=$(id -un)
APP_GROUP=$(id -gn)
APP_HOME=$HOME
WARNINGS=()
as_user() { env HOME="$APP_HOME" "$@"; }
setup_env_and_data
"""


# $1 = setup_vps.sh, $2 = meminfo palsu, $3 = --swap-size (kosong = otomatis), $4 = file swap yang sudah aktif.
# Fungsi yang mengubah sistem diganti: hanya mencetak CREATE/FSTAB/SWAPPINESS. Env SERVICE_KB = memori service.
SWAP_HARNESS = r"""
source "$1"
set +e +u
trap - ERR
MEMINFO_FILE=$2
OPT_NO_SWAP=${NO_SWAP:-0}
OPT_SWAP_GB=$3
ACTIVE=" $4 "
WARNINGS=()
is_wsl() { return 1; }
service_mem_kb() { echo "${SERVICE_KB:-0}"; }
swap_active() { [[ $ACTIVE == *" $1 "* ]]; }
swap_size_kb() { if swap_active "$1"; then echo $((8 * GIB_KB)); else echo 0; fi; }
swapon() { return 1; }
create_swapfile() { echo "CREATE $1 $2"; ACTIVE="$ACTIVE$1 "; }
ensure_fstab_entry() { echo "FSTAB $1"; }
apply_swappiness() { echo "SWAPPINESS"; }
setup_swap
"""


def meminfo(total_gb: float, *, total_kb: int | None = None) -> str:
    kb = int(total_gb * 1048576) if total_kb is None else total_kb
    return (
        f"MemTotal:       {kb} kB\nMemFree:        {kb // 2} kB\n"
        f"MemAvailable:   {kb // 2} kB\nSwapTotal:      0 kB\n"
    )


def gib_kb(gb: float) -> int:
    return int(gb * 1048576)


@unittest.skipUnless(sys.platform.startswith("linux") and BASH and PYTHON3, "butuh Linux, bash, dan python3")
class SetupEnvLowMemoryTest(unittest.TestCase):
    def run_setup(self, total_gb: float, *, existing: str | None = None, example: str | None = None,
                  total_kb: int | None = None):
        tmp = tempfile.TemporaryDirectory(prefix="tts-setup-")
        self.addCleanup(tmp.cleanup)
        app = Path(tmp.name) / "app"
        app.mkdir()
        if example is None:
            shutil.copy(CPU_DIR / ".env.example", app / ".env.example")
        else:
            (app / ".env.example").write_text(example, encoding="utf-8")
        if existing is not None:
            (app / ".env").write_text(existing, encoding="utf-8")
            os.chmod(app / ".env", 0o600)
        fake = Path(tmp.name) / "meminfo"
        fake.write_text(meminfo(total_gb, total_kb=total_kb), encoding="ascii")
        env = {key: value for key, value in os.environ.items() if key not in ("LOW_MEMORY", "DATA_DIR")}
        proc = subprocess.run(
            [BASH, "-c", HARNESS, "harness", str(SCRIPT), str(fake), str(app)],
            capture_output=True, text=True, timeout=120, env=env,
        )
        return proc, app

    def env_values(self, app: Path) -> dict:
        return client_local.parse_env_text((app / ".env").read_text(encoding="utf-8"))

    def test_new_env_on_small_ram_enables_low_memory(self):
        proc, app = self.run_setup(5.8)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        values = self.env_values(app)
        self.assertEqual(values.get("LOW_MEMORY"), "1")
        self.assertRegex(values.get("TTS_API_KEY", ""), r"^[0-9a-f]{64}$")
        text = (app / ".env").read_text(encoding="utf-8")
        active = [line for line in text.splitlines() if line.startswith("LOW_MEMORY")]
        self.assertEqual(active, ["LOW_MEMORY=1"])
        self.assertNotIn("# LOW_MEMORY=", text, "baris contoh diganti, bukan diduplikasi")
        self.assertIn("# LOW_MEMORY_SCOPE=lm", text, "LOW_MEMORY_SCOPE tetap berkomentar")
        example = (app / ".env.example").read_text(encoding="utf-8").splitlines()
        changed = [line for line in text.splitlines() if line not in example]
        self.assertEqual(sorted(changed), sorted(["LOW_MEMORY=1", f"TTS_API_KEY={values['TTS_API_KEY']}"]))
        self.assertEqual(oct((app / ".env").stat().st_mode & 0o777), oct(0o600))
        self.assertIn("mode hemat RAM diaktifkan", proc.stdout)
        self.assertIn("5.8 GB", proc.stdout)

    def test_new_env_on_8gb_keeps_low_memory_off(self):
        proc, app = self.run_setup(7.7)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("LOW_MEMORY", self.env_values(app))
        self.assertIn("# LOW_MEMORY=0", (app / ".env").read_text(encoding="utf-8"))
        self.assertNotIn("hemat RAM", proc.stdout)

    def test_existing_env_is_never_modified(self):
        original = "TTS_API_KEY=abc\nLOG_LEVEL=INFO\n"
        proc, app = self.run_setup(5.8, existing=original)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual((app / ".env").read_text(encoding="utf-8"), original)
        self.assertIn("tidak diubah", proc.stdout)
        self.assertIn("LOW_MEMORY=1", proc.stdout, "saran menambahkan sendiri")
        proc, app = self.run_setup(5.8, existing="TTS_API_KEY=abc\nLOW_MEMORY=yes\n")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("disarankan mode hemat RAM", proc.stdout, "sudah aktif: tanpa saran")

    def test_example_without_low_memory_line_gets_it_appended(self):
        proc, app = self.run_setup(5.0, example="# contoh\nTTS_API_KEY=\nTTS_HOST=127.0.0.1\n")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        values = self.env_values(app)
        self.assertEqual((values.get("LOW_MEMORY"), values.get("TTS_HOST")), ("1", "127.0.0.1"))
        self.assertTrue((app / ".env").read_text(encoding="utf-8").endswith("LOW_MEMORY=1\n"))

    def test_ram_just_below_threshold_is_not_printed_as_7_5(self):
        # Dibulatkan satu desimal, MemTotal 7,45-7,5 GiB tertulis "7.5 GB (< 7,5 GB)"; nilai lain tetap satu desimal.
        for total_kb, shown in ((7864319, "7.49"), (7840000, "7.47"), (7811892, "7.45"), (7811891, "7.4"),
                                (6081740, "5.8")):
            with self.subTest(total_kb=total_kb):
                proc, _ = self.run_setup(0, total_kb=total_kb)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn(f"RAM fisik {shown} GB (< 7,5 GB): mode hemat RAM diaktifkan", proc.stdout)
                proc, _ = self.run_setup(0, total_kb=total_kb, existing="TTS_API_KEY=abc\n")
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn(f"RAM fisik {shown} GB (< 7,5 GB): disarankan mode hemat RAM", proc.stdout)
        proc, _ = self.run_setup(0, total_kb=7864320)
        self.assertNotIn("hemat RAM", proc.stdout)


@unittest.skipUnless(sys.platform.startswith("linux") and BASH, "butuh Linux dan bash")
class SetupSwapDecisionTest(unittest.TestCase):
    """Swap ditambah bila RAM bebas + swap bebas < kebutuhan cek RAM saat model dimuat (11,5 GB) + cadangan 1 GB."""

    def run_swap(self, total, available, swap_total, swap_free=None, *, swap_size="", active="", **env):
        tmp = tempfile.TemporaryDirectory(prefix="tts-swap-")
        self.addCleanup(tmp.cleanup)
        fake = Path(tmp.name) / "meminfo"
        swap_free = swap_total if swap_free is None else swap_free
        fake.write_text(
            f"MemTotal:       {gib_kb(total)} kB\nMemFree:        {gib_kb(available / 2)} kB\n"
            f"MemAvailable:   {gib_kb(available)} kB\nSwapTotal:      {gib_kb(swap_total)} kB\n"
            f"SwapFree:       {gib_kb(swap_free)} kB\n",
            encoding="ascii",
        )
        run_env = {**os.environ, **env}
        proc = subprocess.run(
            [BASH, "-c", SWAP_HARNESS, "harness", str(SCRIPT), str(fake), swap_size, active],
            capture_output=True, text=True, timeout=60, env=run_env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout + proc.stderr

    def created(self, out: str) -> list[str]:
        return [line for line in out.splitlines() if line.startswith("CREATE ")]

    def test_provider_swap_that_check_memory_would_refuse_gets_extra_swap(self):
        # VPS 6 GB (MemTotal 5,8 GiB, bebas 4,9) + swap provider 6,5 GiB: total 12,3 >= 12, tetapi saat dimuat
        # check_memory melihat 4,9 + 6,5 = 11,4 < 11,5 dan menolak. Sekarang swap ditambah.
        out = self.run_swap(5.8, 4.9, 6.5)
        self.assertEqual(self.created(out), ["CREATE /swapfile 8"], out)
        self.assertNotIn("tidak perlu", out)
        out = self.run_swap(5.8, 4.9, 6.5, active="/swapfile")  # swap provider = /swapfile -> file kedua
        self.assertEqual(self.created(out), ["CREATE /swapfile2 8"], out)

    def test_swap_size_closes_the_gap(self):
        out = self.run_swap(3.8, 3.3, 0)  # 12,5 - 3,3 = 9,2 GiB kurang -> 10 GB (minimal 8)
        self.assertEqual(self.created(out), ["CREATE /swapfile 10"], out)
        self.assertIn("FSTAB /swapfile", out)

    def test_enough_free_memory_adds_nothing(self):
        out = self.run_swap(8.0, 7.2, 8.0)  # 7,2 + 8 = 15,2 >= 12,5
        self.assertEqual(self.created(out), [], out)
        self.assertIn("tidak perlu", out)
        self.assertIn("SWAPPINESS", out)
        out = self.run_swap(64.0, 60.0, 0)  # jauh di atas, tanpa swap: tidak ada yang diubah
        self.assertEqual(self.created(out), [], out)
        self.assertNotIn("SWAPPINESS", out)
        # Setup dijalankan ulang saat service hidup dengan model dimuat: memorinya dihitung (dilepas saat restart).
        out = self.run_swap(7.7, 1.2, 8.0, 7.0, SERVICE_KB=str(gib_kb(5.5)))
        self.assertEqual(self.created(out), [], out)
        out = self.run_swap(7.7, 1.2, 8.0, 7.0, active="/swapfile")  # tanpa memori service: kurang
        self.assertEqual(self.created(out), ["CREATE /swapfile2 8"], out)

    def test_explicit_options_unchanged(self):
        out = self.run_swap(64.0, 60.0, 0, swap_size="12")
        self.assertEqual(self.created(out), ["CREATE /swapfile 12"], out)
        out = self.run_swap(5.8, 4.9, 0, NO_SWAP="1")
        self.assertEqual(self.created(out), [], out)
        self.assertIn("Dilewati (--no-swap)", out)

    def test_service_memory_is_read_from_proc(self):
        script = (f'source "{SCRIPT}"; set +e +u; trap - ERR; '
                  'service_main_pid() { echo "$$"; }; a=$(service_mem_kb); '
                  'service_main_pid() { echo 0; }; b=$(service_mem_kb); '
                  'service_main_pid() { :; }; c=$(service_mem_kb); echo "$a $b $c"')
        proc = subprocess.run([BASH, "-c", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        values = [int(value) for value in proc.stdout.split()]
        self.assertGreater(values[0], 0, "RssAnon + VmSwap proses bash ini")
        self.assertEqual(values[1:], [0, 0])


if __name__ == "__main__":
    unittest.main()
