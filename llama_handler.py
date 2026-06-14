from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch

class LlamaHandler:
    def __init__(self, model_name="meta-llama/Llama-3.1-8B", device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Loading Llama 3.1 8B on {self.device}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_auth_token=True
        )

        if self.device == 'cuda':
            # GPU settings
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.float16,
                use_auth_token=True,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True
                )
            )
        else:
            # CPU settings
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                use_auth_token=True,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
                offload_folder="offload",  # Directory for disk offloading
                offload_state_dict=True,   # Enable state dict offloading
                device_map={"": "cpu"}     # Force CPU mapping
            )

    def generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if self.device == 'cuda':
            inputs = inputs.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.95,
                top_k=40,
                num_return_sequences=1,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.2
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)[len(prompt):]