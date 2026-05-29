import gradio as gr

from parakeet_openai_server import engine

def transcribe(audio_filepath: str):
    # engine.transcribe_path expects a filesystem path
    text = engine.transcribe_path(audio_filepath)
    return text

with gr.Blocks() as demo:
    gr.Markdown("# Parakeet — Transcription demo")
    audio = gr.Audio(source="upload", type="filepath", label="Upload audio")
    out = gr.Textbox(label="Transcription")
    btn = gr.Button("Transcribe")
    btn.click(fn=transcribe, inputs=audio, outputs=out)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
