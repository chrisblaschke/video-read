// Log what the provider says it served and what each request carried. Changes nothing.
import { appendFileSync } from "node:fs";

export default function (pi: any) {
	const log = (o: object) => appendFileSync(process.env.BENCH_AUDIT!, JSON.stringify(o) + "\n");
	pi.on("before_provider_request", ({ payload }: any) => {
		const parts = (payload.input ?? payload.messages).flatMap((i: any) => [i.output ?? i.content ?? []].flat())
			.flatMap((p: any) => p?.type === "tool_result" ? p.content : p); // Anthropic nests results in user messages.
		const count = (...types: string[]) => parts.filter((p: any) => types.includes(p?.type)).length;
		log({ request: payload.model, effort: payload.reasoning?.effort, tools: payload.tools?.map((t: any) => t.name), images: count("input_image", "image"), audio: count("input_audio") });
	});
	pi.on("provider_stream_event", (e: any) => {
		const r = (e.event ?? e.data ?? e)?.response;
		if (r?.usage) log({ served: r.model, effort: r.reasoning?.effort, usage: r.usage });
	});
}
