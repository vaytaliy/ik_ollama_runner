import aiohttp
import asyncio
from helpers import UIHelper, YamlMainConfig, Web, PathHelper, IkBuild, FileResult, LLamaSetup
import os
from pathlib import Path
import sys

async def main(main_config: YamlMainConfig, app_dir):
    
    c = LLamaSetup.get_setup(main_config.mode)

    models = main_config.get_models()
    
    download_dtl = []

    for model in models:
        if not model.gguf_is_exists_in_path(app_dir):
            print(f"{model.model_name}: Model's GGUF not found in cache, downloading..")            
            download_dtl.append(
                {'model': model.model_name, 
                 'url': model.llm_url, 
                 'type': 'gguf'}
            )
        
        if not model.mmproj_is_exists_in_path(app_dir):
            print(f"{model.model_name}: Model's mmproj file not found in cache, downloading..")            
            download_dtl.append(
                {'model': model.model_name, 
                 'url': model.mmproj_url, 
                 'type': 'mmproj'}
            )

    PathHelper.create_directory_if_not_exists(app_dir + '/' +  main_config.models_path)

    async with aiohttp.ClientSession() as session:
        download_tasks = []
        for dl_url in download_dtl:
            fn = Web.download_chunked_file(
                    session=session,
                    url=dl_url['url'],
                    models_path=app_dir + '/' + main_config.models_path,
                    chunk_cb=lambda downloaded_size, total_size: 
                        UIHelper.print_progress(
                            message=dl_url['model'] + " " + dl_url['type'], 
                            downloaded_size=downloaded_size, 
                            total_size=total_size
                        )
            )
            download_tasks.append(fn)

        await asyncio.gather(*download_tasks)
    
    print("Model files initialization complete")
    print("Checking cached build files from ik_repo..")

    PathHelper.create_directory_if_not_exists(app_dir + '/' +  main_config.build_path)

    async with aiohttp.ClientSession() as session:        
        download_build_file_tasks = []

        for build_file in [c.swap_yaml, c.containerfile]:
            build_file_url = Path(app_dir) / Path(main_config.build_path) / Path(build_file)
            if not build_file_url.exists():
                fn = Web.download_file(
                    session=session, 
                    url=f'{main_config.ik_conf_url}/{build_file}', 
                    target_path= str(build_file_url)
                )
                download_build_file_tasks.append(fn)
        
        print(download_build_file_tasks)
        file_results: list[FileResult] = await asyncio.gather(*download_build_file_tasks)
        for fr in file_results:
            with open(fr.target_path, mode="wb") as file:
                file.write(fr.content)

        print("Build files downloaded..")

    dockerfile_path = f"{app_dir}/{main_config.build_path}/{c.containerfile}"

    if main_config.mode == 'cuda':
        IkBuild.replace_image_args(dockerfile_path, main_config.cuda_docker_arch, main_config.cuda_version)
    IkBuild.add_models(str(Path(app_dir) / Path(main_config.build_path) / Path(c.swap_yaml)), models)

    print("Building docker image..")

    IkBuild.build_docker_image(
        dockerfile_path=dockerfile_path,
        target='full',
        context_path= f"{app_dir}/{main_config.build_path}",
        tag=c.full_docker_image
    )
    print("Full image finished building")

    IkBuild.build_docker_image(
        dockerfile_path=dockerfile_path,
        target='swap',
        context_path=f"{app_dir}/{main_config.build_path}",
        tag=c.swap_docker_image
    )
    print("Swap image finished building")
    print("Starting container")

    IkBuild.start_container(
        image=c.swap_docker_image, 
        container_name=main_config.container_name, 
        port=str(main_config.ollama_port), 
        model_dir=f"{app_dir}/{main_config.models_path}",
        mode=main_config.mode
    )

if __name__ == "__main__":
    models_conf_path = 'conf.yaml'
    app_dir = PathHelper.get_app_dir()

    if len(sys.argv) > 1:
        models_conf_path = sys.argv[1]

    main_config = YamlMainConfig(app_dir + '/' + models_conf_path)
    
    try:
        asyncio.run(main(main_config=main_config, app_dir=app_dir))
    except KeyboardInterrupt:
        print("Process interrupted..")
    IkBuild.delete_container_by_name(main_config.container_name)