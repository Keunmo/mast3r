from pathlib import Path
import subprocess
import os
import cv2


def downsize_frames(images_dir: Path, downsize_dir: Path, downsize: tuple):
    if not downsize_dir.exists():
        os.makedirs(downsize_dir)

    for idx, image_path in enumerate(images_dir.iterdir()):
        image = cv2.imread(image_path)
        image = cv2.resize(image, downsize)
        downsize_path = downsize_dir / image_path.name
        cv2.imwrite(downsize_path, image)


def extract_frames_from_video(video_path: Path, images_dir: Path):
    # assert images_dir.exists()
    if not images_dir.exists():
        images_dir.mkdir(parents=True)
    # video_path = input_dir / 'images.mp4'

    # Extract frames.
    frames_format = 'out-%012d.jpg'
    cmd = [
        'ffmpeg',
        '-hide_banner', '-loglevel', 'warning', '-nostats',
        '-i', video_path.as_posix(),
        '-vsync', '0',
        '-qmin', '1',
        '-q:v', '1',
        (images_dir / frames_format).as_posix(),
    ]
    subprocess.run(cmd, check=True)

    # Extract timestamps.
    cmd = [
        'ffprobe',
        '-hide_banner', '-loglevel', 'warning',
        '-f', 'lavfi',
        '-i', f'movie={video_path.as_posix()}',
        '-show_entries', 'frame=pkt_pts',
        '-of', 'csv=p=0',
    ]
    result = subprocess.run(cmd,
                            check=True,
                            capture_output=True,
                            text=True)
    # Convert list of newline separated chars to list of strings.
    timestamps = ''.join(result.stdout).split()

    # Extract time origin (timestamp of the first pose).
    # poses = read_csv(input_dir / 'poses.txt')
    # assert len(poses) == len(timestamps)
    # time_origin = int(poses[0][0])

    # Rename all image data.
    for idx, timestamp in enumerate(timestamps):
        image_path = images_dir / (frames_format % (idx + 1))
        output_path = images_dir / (str(int(timestamp)) + '.jpg')
        image_path.rename(output_path)


def sampler(images_dir: Path, sampled_dir: Path, interval: int):
    if not sampled_dir.exists():
        os.makedirs(sampled_dir)

    # make symplink images_dir to sampled_dir
    for idx, image_path in enumerate(images_dir.iterdir()):
        if idx % interval == 0:
            sampled_path = sampled_dir / image_path.name
            os.symlink(image_path, sampled_path)


# leave only 1/interval images
def sampler2(images_dir: Path, interval: int):
    for idx, image_path in enumerate(images_dir.iterdir()):
        if idx % interval != 0:
            os.remove(image_path)



if __name__ == "__main__":
    # video_path = Path('/home/keunmo/workspace/gaussian-grouping/dataset/seerslab_office_objs/20250311_122332.mp4')
    images_dir = Path('/home/keunmo/workspace/mast3r/dataset/superswift/images_from_vid1')
    # extract_frames_from_video(video_path, images_dir)
    
    # images_small = Path('/home/keunmo/workspace/gaussian-grouping/dataset/seerslab_office_objs/frames_small')
    # downsize_frames(images_dir, images_small, (480, 480))

    sampled_dir = Path('/home/keunmo/workspace/mast3r/dataset/superswift/images_from_vid1_samp5')
    sampler(images_dir, sampled_dir, 5)