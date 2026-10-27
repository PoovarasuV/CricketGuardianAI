import unittest
import os
import tempfile
import subprocess

def convert_to_h264(input_path: str, output_path: str) -> bool:
    command = [
        "ffmpeg", "-y", "-i", input_path,
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", output_path
    ]
    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return result.returncode == 0

class TestFFmpegPipeline(unittest.TestCase):
    def test_ffmpeg_execution_and_transcoding(self):
        temp_dir = tempfile.gettempdir()
        dummy_input = os.path.join(temp_dir, "test_input.mp4")
        dummy_output = os.path.join(temp_dir, "test_output_h264.mp4")

        # Programmatically synthesize 1s test video via FFmpeg
        gen_cmd = [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=1:size=640x480:rate=30",
            "-vcodec", "mpeg4", dummy_input
        ]
        subprocess.run(gen_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        success = convert_to_h264(dummy_input, dummy_output)

        self.assertTrue(success)
        self.assertTrue(os.path.exists(dummy_output))
        self.assertGreater(os.path.getsize(dummy_output), 0)

        # Cleanup
        if os.path.exists(dummy_input): os.remove(dummy_input)
        if os.path.exists(dummy_output): os.remove(dummy_output)

if __name__ == "__main__":
    unittest.main()