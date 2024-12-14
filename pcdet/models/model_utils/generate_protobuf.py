import os
import subprocess
import sys

def check_protoc_version():
    try:
        version_output = subprocess.check_output(["protoc", "--version"]).decode("utf-8").strip()
        print(f"Current protoc version: {version_output}")
        return version_output
    except FileNotFoundError:
        print("Error: protoc is not installed. Please install it and try again.")
        sys.exit(1)

def regenerate_proto(proto_file, output_dir="."):
    if not os.path.exists(proto_file):
        print(f"Error: {proto_file} does not exist.")
        sys.exit(1)
    
    try:
        print(f"Regenerating {proto_file} to {output_dir}...")
        subprocess.run(["protoc", f"--python_out={output_dir}", proto_file], check=True)
        print(f"Successfully regenerated {proto_file} to {output_dir}.")
    except subprocess.CalledProcessError as e:
        print(f"Error during protoc execution: {e}")
        sys.exit(1)

def main():
    # プロトコルバッファファイル名を指定
    proto_file = "VFE.proto"  # 必要に応じて変更してください

    # protocのバージョンを確認
    protoc_version = check_protoc_version()

    # 再生成を実行
    regenerate_proto(proto_file, output_dir=".")

if __name__ == "__main__":
    main()
