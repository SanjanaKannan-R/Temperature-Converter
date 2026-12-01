
import gradio as gr
from smolagents import CodeAgent, ToolCallingAgent, tool, LiteLLMModel

# Configure model
model = LiteLLMModel(
    model_id="ollama_chat/qwen2.5:3b",
    api_base="http://localhost:11434",
    api_key="ollama"
)

# Define temperature conversion tool
@tool
def celsius_to_fahrenheit(celsius: float) -> float:
    """Convert Celsius temperature to Fahrenheit.

    Args:
        celsius: Temperature in degrees Celsius.
    """
    return (celsius * 9/5) + 32

# Configure CodeAgent
code_agent = CodeAgent(
    tools=[celsius_to_fahrenheit],
    model=model
)

# Configure ToolCallingAgent
tool_agent = ToolCallingAgent(
    tools=[celsius_to_fahrenheit],
    model=model
)

def convert_temperature(celsius: float | None) -> tuple[str, str]:
    if celsius is None:
        raise gr.Error("Enter a temperature in Celsius.")

    task = f"Convert {celsius:g} degrees Celsius to Fahrenheit."
    code_result = code_agent.run(task)
    tool_result = tool_agent.run(task)
    return str(code_result), str(tool_result)


with gr.Blocks(title="Temperature Converter Agents") as demo:
    gr.Markdown("# Temperature Converter\nCompare CodeAgent and ToolCallingAgent.")
    celsius_input = gr.Number(label="Temperature (°C)", value=25)
    convert_button = gr.Button("Convert")
    with gr.Row():
        code_output = gr.Textbox(label="CodeAgent", lines=3)
        tool_output = gr.Textbox(label="ToolCallingAgent", lines=3)

    convert_button.click(
        fn=convert_temperature,
        inputs=celsius_input,
        outputs=[code_output, tool_output],
    )


if __name__ == "__main__":
    demo.launch()
