from llm_gateway import call_llm_result


def main():

    result = call_llm_result(
        prompt="Introduce yourself as Saarthi in one sentence.",
        max_tokens=500
    )

    print(result.model_dump_json(indent=2))

    print("Generation complete:", result.is_complete)


if __name__ == "__main__":
    main()