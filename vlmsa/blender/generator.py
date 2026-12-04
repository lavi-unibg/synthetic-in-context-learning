"""Generator for the Blender rendering pipeline."""

import os
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional
from dotenv import find_dotenv, load_dotenv

from vlmsa.clevr.adapter import ClevrTaskAdapter
from vlmsa.log import logger

load_dotenv(find_dotenv(), override=True)


class BlenderSceneGenerator:
    """Python interface to launch 3D scene generation via Blender CLI."""

    def __init__(
        self,
        blender_executable: Optional[str] = None,
        script_path: Optional[str] = None,
    ):
        r"""Initializes the generator.

        Automatically resolves:
        1. The Blender executable (from parameter, .env file, standard Windows path, or PATH).
        2. The project root and the path to `render_scene.py`.
        """

        candidate = (
            blender_executable
            or os.getenv("BLENDER_PATH")
            or shutil.which("blender")
            or "blender"
        )

        self.blender_bin = candidate

        # Identify the current directory (e.g., .../src) and project root
        current_dir = Path(__file__).parent.resolve()
        self.project_root = current_dir.parent.resolve() if current_dir.name == "src" else current_dir.resolve()

        # Find the render_scene.py script
        if script_path is None:
            candidates = [
                self.project_root / "vlmsa" / "blender" / "render_scene.py",
                self.project_root / "src" / "blender" / "render_scene.py",
                current_dir / "render_scene.py",
            ]
            found_path = next((p for p in candidates if p.exists()), candidates[0])
            self.script_path = found_path.resolve()
        else:
            self.script_path = Path(script_path).resolve()

        if not self.script_path.exists():
            logger.error(f"[BlenderSceneGenerator] Script render_scene.py NOT found at: {self.script_path}")

    def generate_standardized_clevr_dataset(
    self,
    clevr_repo_dir: str,
    output_dir: str = "data/raw/clevr",
    num_images: int = 10,
    use_gpu: bool = True,
    ) -> str:
        """Full pipeline: Renders CLEVR scenes, generates VQA questions, and outputs standardized tasks."""
        
        clevr_dir = Path(clevr_repo_dir).resolve()
        
        out_dir_rel = Path(output_dir)
        images_dir_rel = out_dir_rel / "images"
        final_tasks_file_rel = out_dir_rel / "tasks.json"

        out_dir_abs = out_dir_rel.resolve()
        images_dir_abs = images_dir_rel.resolve()
        scenes_file_abs = out_dir_abs / "CLEVR_scenes.json"
        raw_questions_file_abs = out_dir_abs / "CLEVR_questions_raw.json"
        
        out_dir_abs.mkdir(parents=True, exist_ok=True)
        images_dir_abs.mkdir(parents=True, exist_ok=True)

        # Step 1: Render 3D Scenes via Blender
        logger.info(f"[Pipeline] Step 1/3: Rendering {num_images} CLEVR scenes with Blender...")

        img_gen_dir = clevr_dir / "image_generation"
        render_script = img_gen_dir / "render_images.py"

        # Absolute paths for CLEVR assets
        base_scene = img_gen_dir / "data" / "base_scene.blend"
        properties_json = img_gen_dir / "data" / "properties.json"
        shape_dir = img_gen_dir / "data" / "shapes"
        material_dir = img_gen_dir / "data" / "materials"

        cmd_render = [
            str(self.blender_bin),
            "-noaudio",
            "--background",
            "--python", str(render_script),
            "--",
            "--base_scene_blendfile", str(base_scene),
            "--properties_json", str(properties_json),
            "--shape_dir", str(shape_dir),
            "--material_dir", str(material_dir),
            "--output_scene_file", str(scenes_file_abs),
            "--output_image_dir", str(images_dir_abs),
            "--num_images", str(num_images),
            "--use_gpu", "1" if use_gpu else "0"
        ]

        result = subprocess.run(cmd_render, cwd=img_gen_dir)
        if result.returncode != 0:
            logger.error(f"[Pipeline] Blender exited with error code {result.returncode}")

        if not scenes_file_abs.exists():
            raise FileNotFoundError(
                f"Step 1 failed: Blender did not generate the scene file at {scenes_file_abs}."
            )

        # Step 2: Generate CLEVR VQA Questions
        logger.info("[Pipeline] Step 2/3: Generating CLEVR questions from scene graph...")
        
        question_dir = clevr_dir / "question_generation"
        question_script = question_dir / "generate_questions.py"
        metadata_file = question_dir / "metadata.json"
        synonyms_file = question_dir / "synonyms.json"

        cmd_questions = [
            "python", str(question_script),
            "--input_scene_file", str(scenes_file_abs),
            "--output_questions_file", str(raw_questions_file_abs),
            "--metadata_file", str(metadata_file),
            "--synonyms_json", str(synonyms_file),
        ]
        
        # Execute with cwd set to the question_generation directory
        subprocess.run(cmd_questions, check=True, cwd=question_dir)

        # Step 3: Convert into standardized task format
        logger.info("[Pipeline] Step 3/3: Converting questions to standardized MCQ format...")
        adapter = ClevrTaskAdapter(source_name="clevr")
        
        adapter.convert_questions_file(
            clevr_questions_json=str(raw_questions_file_abs),
            image_dir_path=images_dir_rel.as_posix(),
            output_tasks_json=final_tasks_file_rel.as_posix(),
        )

        logger.info(f"[Pipeline] Dataset generation completed successfully! Tasks saved to: {final_tasks_file_rel.as_posix()}")
        return final_tasks_file_rel.as_posix()

    def generate_single_scene(
        self,
        objects: List[str],
        direction: str = "front",
        distance: float = 3.0,
        obj1_rotation: float = 0.0,
        obj2_rotation: float = 0.0,
        camera_tilt: float = 85.0,
        camera_pan: float = 45.0,
        camera_height: float = 1.0,
        camera_focal_length: float = 50.0,
        filename_prefix: str = "test_render",
    ) -> subprocess.CompletedProcess:
        """Generates a single scene with specific parameters and objects."""
        if len(objects) != 2:
            raise ValueError("The 'objects' list must contain exactly 2 object names.")

        cmd_args = [
            "--objects", *objects,
            "--direction", direction,
            "--distance-between-objects", str(distance),
            "--object1-rotation", str(obj1_rotation),
            "--object2-rotation", str(obj2_rotation),
            "--filename-prefix", filename_prefix,
            "--camera-tilt", str(camera_tilt),
            "--camera-pan", str(camera_pan),
            "--camera-height", str(camera_height),
            "--camera-focal-length", str(camera_focal_length),
        ]

        return self._run_blender(cmd_args)

    def render_random_scenes(
        self,
        objects: Optional[List[str]] = None,
        max_images: int = 10,
        max_camera_configs: int = 1,
        filename_prefix: str = "sample",
    ) -> subprocess.CompletedProcess:
        """Launches the Blender script in random mode (--render-random) to generate N scenes."""
        cmd_args = [
            "--render-random",
            "--max-images", str(max_images),
            "--max-camera-configs", str(max_camera_configs),
            "--filename-prefix", filename_prefix,
        ]

        if objects:
            cmd_args.extend(["--objects", *objects])

        return self._run_blender(cmd_args)

    def _run_blender(self, script_args: List[str]) -> subprocess.CompletedProcess:
        """Composes and executes the Blender CLI command, forwarding output to console."""
        cmd = [
            str(self.blender_bin),
            "--background",
            "--python",
            str(self.script_path),
            "--",
            *script_args,
        ]

        logger.info(f"[BlenderSceneGenerator] Executing: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                check=True,
                text=True,
                cwd=self.project_root,  # Executes Blender using repository root as working directory
            )
            logger.info("[BlenderSceneGenerator] Execution completed successfully!")
            return result
        except subprocess.CalledProcessError as e:
            logger.error(f"[BlenderSceneGenerator] Error executing Blender (exit code {e.returncode})")
            raise RuntimeError("Blender rendering failed.") from e


if __name__ == "__main__":
    generator = BlenderSceneGenerator()

    # Example: Generating 10 random scenes using Blender native commands
    generator.render_random_scenes(
        max_images=10,
        filename_prefix="sample",
    )