import argparse

from recording import COLOUR_FIELD, duration_seconds, frame_count, lidar_frame, open_recording

IMU_FIELDS = ["IMU_ACC", "IMU_GYRO"]


def main():
    parser = argparse.ArgumentParser(description="Print metadata and fields of an Ouster recording (.osf or .pcap with .json beside it).")
    parser.add_argument("recording")
    args = parser.parse_args()

    source = open_recording(args.recording)
    frame = lidar_frame(source, 0)
    for info in source.sensor_info:
        print(f"model          {info.prod_line}")
        print(f"part number    {info.prod_pn}")
        print(f"serial         {info.sn}")
        print(f"firmware       {info.fw_rev}")
        print(f"lidar mode     {info.config.lidar_mode}")
        print(f"columns        {info.format.columns_per_frame}")
        print(f"channels       {info.format.pixels_per_column}")
        print(f"returns        {info.num_returns}")
    print("fields:")
    for name in sorted(frame.fields):
        field = frame.field(name)
        print(f"  {name:22s} {str(field.dtype):8s} {field.shape}")
    print(f"colour ({COLOUR_FIELD}) {'yes' if frame.has_field(COLOUR_FIELD) else 'no'}")
    imu = [name for name in IMU_FIELDS if frame.has_field(name)]
    print(f"imu            {', '.join(imu) if imu else 'no'}")
    print(f"frames         {frame_count(source)}")
    print(f"duration       {duration_seconds(source):.1f} s")


if __name__ == "__main__":
    main()
