import yaml
from urllib.parse import urlparse
from pathlib import PurePath, Path
import aiofiles
from aiohttp import ClientSession, ClientTimeout
from typing import Callable
import subprocess
import sys
import os
import re

class PathHelper:
    @staticmethod
    def get_file_name_from_url(url: str):
        parsed_url = urlparse(url)
        path = PurePath(parsed_url.path)
        return path.name
    
    @staticmethod
    def create_directory_if_not_exists(dir_path):
        path = Path(dir_path)
        path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def get_app_dir() -> str:
        if getattr(sys, 'frozen', False):
            return os.path.dirname(sys.executable)
        return os.path.dirname(os.path.abspath(__file__))

class FileResult:
    def __init__(self, target_path: str, content: bytes):
        self.target_path = target_path
        self.content = content

class LLamaSetup:
    def __init__(self, swap_yaml, swap_docker_image, full_docker_image, containerfile):
        self.swap_yaml = swap_yaml
        self.swap_docker_image = swap_docker_image
        self.full_docker_image = full_docker_image
        self.containerfile = containerfile

    #modes: cpu, cuda
    @staticmethod
    def get_setup(mode = 'cpu'):
        return LLamaSetup(
            f'ik_llama-{mode}-swap.config.yaml',
            f'ik_llama-{mode}:swap',
            f'ik_llama-{mode}:full',
            f'ik_llama-{mode}.Containerfile'
        )

class Web:
    
    @staticmethod    
    async def download_chunked_file(session: ClientSession, url: str, models_path: str, chunk_cb: Callable[[int, int], None] | None = None):
        timeout = ClientTimeout(total=None, sock_read=60)        
        async with session.get(url, timeout=timeout) as response:
            total_size = int(response.headers.get('Content-Length', 0))
            downloaded_size = 0                
            if "content-disposition" in response.headers:
                header = response.headers["content-disposition"]
                print(header)
                filename = header.split("filename=")[1].strip('"').strip('";')
            else:
                filename = url.split("/")[-1]
            
            full_path = f'{models_path}/{filename}'
            async with aiofiles.open(full_path, mode='wb') as file:
                async for chunk in response.content.iter_chunked(1024 * 1024 * 20):
                    await file.write(chunk)
                    downloaded_size += len(chunk)
                    if chunk_cb:
                        chunk_cb(downloaded_size, total_size)                    
    
    @staticmethod    
    async def download_file(session: ClientSession, url: str, target_path: str) -> FileResult | None:
        async with session.get(url) as response:
            if response.status == 200:
                content = await response.read()
                return FileResult(target_path, content)
            else:
                print(f"Failed to download {url}: Status {response.status}")
                return None

class UIHelper:
    @staticmethod
    def print_progress(message, downloaded_size, total_size):
        if total_size > 0:
            percent = downloaded_size / total_size * 100
            bar_length = 40
            filled_length = int(bar_length * downloaded_size // total_size)
            bar = '█' * filled_length + '-' * (bar_length - filled_length)
            print(f'{message} \r|{bar}| {percent:.2f}% ({downloaded_size}/{total_size} bytes)', end='')
            if downloaded_size >= total_size:
                print()
        else:
            print(f'\rDownloaded {message} {downloaded_size} bytes', end='')

class Model:
    def __init__(
            self, 
            model_name: str, 
            models_path: str,
            llm_file_name: str | None = None,
            mmproj_file_name: str | None = None,         
            llm_url: str | None = None, 
            proxy: str='http://127.0.0.1:9999', 
            mmproj_url: str | None =None, 
            usr_conf=""):
        self.model_name = model_name
        self.proxy = proxy
        self.llm_url = llm_url
        self.mmproj_url = mmproj_url
        self.models_path = models_path

        self.llm = llm_file_name or (PathHelper.get_file_name_from_url(self.llm_url) if self.llm_url else None)
        self.mmproj = mmproj_file_name or mmproj_url
        
        # self.llm_physical_location
        if self.llm is None: raise Exception("Name to file in models folder for llm or path for download URL must be provided") 

        self.llm_physical_location = (Path(models_path) / Path(self.llm))

        # self.llm_physical_location = (Path(models_path) / Path(self.llm_file_name!)) or (Path(models_path) / (PathHelper.get_file_name_from_url(self.llm_url)))
        self.mmproj_url_physical_location = Path(models_path) / PathHelper.get_file_name_from_url(self.mmproj_url) if self.mmproj_url else None
            
        self.conf = self.prep_conf(usr_conf)
    
    def prep_conf(self, usr_conf): 
        return '\n'.join([
            '/app/llama-server',
            f'--model /{str(self.llm_physical_location).replace("\\", "/")}',
            f'--mmproj /{str(self.mmproj_url_physical_location).replace("\\", "/")}' if self.mmproj_url else '',
            usr_conf if usr_conf else ''
        ])
    
    def gguf_is_exists_in_path(self, app_dir: str):
        return (Path(app_dir) / Path(self.llm_physical_location)).exists()

    def mmproj_is_exists_in_path(self, app_dir: str):
        if not self.mmproj_url: return True
        return (Path(app_dir) / Path(self.mmproj_url_physical_location)).exists() if self.mmproj_url_physical_location else False
    
    def add_to_build_config(self, build_yaml_dict: dict):
        build_yaml_dict = build_yaml_dict['models']
        build_yaml_dict[self.model_name] = {}
        build_yaml_dict[self.model_name]['proxy'] = self.proxy
        build_yaml_dict[self.model_name]['cmd'] = self.conf
        return build_yaml_dict  

class YamlMainConfig:
    def __init__(self, models_conf_path: str):
        self.models_conf_path = models_conf_path
        self.config: dict = self._read_conf_get_dict()
        self.mode = self.config['mode']
        self.models_path = self.config['models_path']
        self.build_path = self.config['build_path']
        self.ollama_port = self.config['ollama_port']
        self.ik_conf_url = self.config['ik_conf_url']
        self.container_name = self.config['container_name']
        #cuda specific
        self.cuda_docker_arch: str = self.config.get('cuda_docker_arch', '')
        self.cuda_version: str = self.config.get('cuda_version', '')

    def _read_conf_get_dict(self):
        config: dict | None = None
        with open(self.models_conf_path, 'r') as file:
            return yaml.safe_load(file)
        return {}
        
    def get_models(self):
        models: list[Model] = []
        for mod_name, props in self.config.get('models', {}).items():
            model = Model(
                model_name=mod_name, 
                llm_url=props.get('llm_url', None),
                llm_file_name=props.get('llm_file_name', None),
                mmproj_file_name=props.get('mmproj_file_name', None),
                models_path=self.models_path,
                proxy=props.get('proxy', None),
                mmproj_url=props.get('mmproj_url', None),
                usr_conf=props['config']
            )
            models.append(model)
        return models

class IkBuild:
    @staticmethod
    def add_models(build_yaml_path: str, models: list[Model]):
        cpu_swap_config: dict | None = None
        with open(build_yaml_path, 'r') as file:
            cpu_swap_config = yaml.safe_load(file)
        
        for model in models:
            if cpu_swap_config: model.add_to_build_config(cpu_swap_config)

        swap_yaml = yaml.dump(cpu_swap_config, default_flow_style=False)
        
        with open(build_yaml_path, "w") as file:
            file.write(swap_yaml)

    @staticmethod
    def build_docker_image(
            dockerfile_path: str,
            context_path: str = '.',
            target: str | None = None,
            tag: str | None = None):

        cmd = [
            'docker', 'build',
            '-f', dockerfile_path,
            '-t', tag,
            '--target', target,
            context_path
        ]

        # Remove None args
        cmd = [arg for arg in cmd if arg is not None]

        print(f"\nRunning: {' '.join(cmd)}", flush=True)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # Merge stderr into stdout
            text=True,
            encoding='utf-8',
            bufsize=1  # Line buffered
        )
        if process.stdout:
            for line in process.stdout:
                print(line, end='', flush=True)

        process.wait()

        if process.returncode == 0:
            print(f"\nSuccessfully built: '{tag}'")
        else:
            print(f"\nBuild failed with exit code: {process.returncode}")

        return process.returncode

    @staticmethod
    def delete_container_by_name(container_name: str):
        print(f"Cleaning-up container {container_name}")        
        subprocess.run(
            ['docker', 'rm', container_name, '-f'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        print(f"Cleaned-up container {container_name}")

    @staticmethod
    def replace_image_args(dockerfile_path: str, cuda_docker_arch: str, cuda_version: str):
        print(cuda_docker_arch)
        print(cuda_version)
        replacements = {
            'CUDA_VERSION':    cuda_version,
            'CUDA_DOCKER_ARCH': cuda_docker_arch,
        }

        with open(dockerfile_path, 'r') as f:
            content = f.read()

        for arg, value in replacements.items():
            # Matches:  ARG CUDA_VERSION=12.6.2
            # Also:     ARG CUDA_DOCKER_ARCH=86 # some comment - preserves comment
            pattern     = rf'^(ARG {arg}=)[^\s#]*([ \t]*#.*)?$'
            replacement = rf'ARG {arg}={value}\2'

            new_content, _ = re.subn(pattern, replacement, content, flags=re.MULTILINE)
            content = new_content

        print(dockerfile_path)
        with open(dockerfile_path, 'w') as f:
            f.write(content)

    @staticmethod
    def start_container(
            image: str,
            container_name: str,
            port: str,
            model_dir: str,
            mode: str,
            detach: bool = True,
        ):

        print(f"Checking for existing container '{container_name}'...", flush=True)

        stop = subprocess.run(
            ['docker', 'stop', container_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if stop.returncode == 0:
            print(f"Stopped '{container_name}'.", flush=True)
            subprocess.run(
                ['docker', 'rm', container_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            print(f"Removed '{container_name}'.", flush=True)
        else:
            print(f"No existing container '{container_name}' found.", flush=True)

        cmd = [
            'docker', 'run',
            '--name', container_name,
            '-p', f'{port}:8080',
            '-v', f'{model_dir}:/models:ro',
            '--restart', 'unless-stopped',
            '--runtime' if mode == 'cuda' else '', 'nvidia' if mode == 'cuda' else ''
        ]

        if detach:
            cmd.append('-d')

        cmd.append(image)

        print(f"Starting '{container_name}'...", flush=True)
        print(f"Running: {' '.join(cmd)}", flush=True)

        if detach:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            if result.returncode == 0:
                container_id = result.stdout.strip()
                print(f"Container started: {container_id[:12]}", flush=True)

                # Stream logs after detached start
                print(f"Streaming logs (Ctrl+C to stop following)...", flush=True)
                log_process = subprocess.Popen(
                    ['docker', 'logs', '-f', container_name],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding='utf-8',
                    bufsize=1
                )
                try:
                    if log_process.stdout:
                        for line in log_process.stdout:
                            print(line, end='', flush=True)
                except KeyboardInterrupt:
                    print(f"\nStopped following logs. Container still running.")
                    log_process.terminate()
            else:
                print(f"Failed to start '{container_name}': {result.stderr}", flush=True)

            return result.returncode

        else:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                bufsize=1
            )
            try:
                if process.stdout:
                    for line in process.stdout:
                        print(line, end='', flush=True)
            except KeyboardInterrupt:
                print(f"\nInterrupted.")
                process.terminate()

            process.wait()

            if process.returncode == 0:
                print(f"Container '{container_name}' exited successfully.")
            else:
                print(f"Container exited with code: {process.returncode}")

            IkBuild.delete_container_by_name(container_name)
            return process.returncode