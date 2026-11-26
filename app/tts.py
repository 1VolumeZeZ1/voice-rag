import edge_tts

async def synthesize(text: str, output_path: str):
    communicate = edge_tts.Communicate(text, "ru-RU-SvetlanaNeural")
    await communicate.save(output_path)