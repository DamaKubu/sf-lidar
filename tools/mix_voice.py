"""Puts your recorded voice on the final cut and lowers the music while you speak.
python3 tools/mix_voice.py my_voice.wav            -> out/final_video/final_cut_voice.mp4
Options: --offset 0.5 (start the recording later, seconds), --captions (use the captioned cut), --out file.mp4"""
import argparse
import shutil
import subprocess
from pathlib import Path
from settings import DATA_DIR

HERE = DATA_DIR / "out" / "final_video"
VOICE_FILTER = "highpass=f=75,acompressor=threshold=-20dB:ratio=3:attack=5:release=90,loudnorm=I=-16:TP=-2:LRA=9"
MUSIC_LUFS = -24
DUCK_FILTER = "sidechaincompress=threshold=0.02:ratio=2.2:attack=120:release=700:knee=4"
MASTER_FILTER = "loudnorm=I=-14:TP=-1.5:LRA=11"
RATE = 48000


def ffmpeg_path():
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("voice")
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--captions", action="store_true")
    parser.add_argument("--out", default=str(HERE / "final_cut_voice.mp4"))
    args = parser.parse_args()
    video = HERE / ("final_cut_music.mp4" if args.captions else "final_cut_clean.mp4")
    delay = round(args.offset * 1000)
    graph = (f"[1:a]aformat=channel_layouts=mono,{VOICE_FILTER},aresample={RATE},adelay={delay},apad,asplit=2[key][say];"
             f"[say]pan=stereo|c0=c0|c1=c0[voice];"
             f"[0:a]loudnorm=I={MUSIC_LUFS}:TP=-3,aresample={RATE}[music];[music][key]{DUCK_FILTER}[low];"
             f"[voice][low]amix=inputs=2:normalize=0:duration=shortest,{MASTER_FILTER}[out]")
    command = [ffmpeg_path(), "-y", "-v", "error", "-i", str(video), "-i", args.voice, "-filter_complex", graph, "-map", "0:v", "-map", "[out]",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(RATE), "-movflags", "+faststart", "-shortest", args.out]
    subprocess.run(command, check=True)
    print(args.out)


if __name__ == "__main__":
    main()
