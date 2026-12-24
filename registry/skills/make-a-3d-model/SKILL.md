---
name: make-a-3d-model
description: Make a 3D model with a Blender Python script.
---

## When to use
The person wants an object or a scene as a 3D model.

## Ask the person
- What is it for: a game, the web, a picture or printing?
- Sizes, style, and the file type: .blend, .glb or .stl?
Ask only what the folder and the request do not answer.

## Steps
1. Check that Blender is there: run 'blender --version'. If not, say so and ask.
2. Write one script, model.py, that clears the scene and builds the object from simple parts with bpy.
3. Use real units. Name each object. Keep sizes as variables at the top.
4. Add materials, one light and one camera.
5. Export to the asked file and render one preview PNG.
6. Run: blender --background --python model.py

## Before you say done
- The command ended without a traceback.
- The output files exist and are not empty.
- Print the object sizes and the face count.
- Say that the person must look at the preview: you may not be able to see it.
