import {once} from 'node:events';
import { existsSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, {type ExecutionContext} from 'ava';
import {WebSocket, WebSocketServer} from 'ws';
import {
	CloudAudioError,
	CloudAudioUnsupportedError,
	supportsCloudAudio,
	synthesizeCloudSpeech,
	transcribeCloudAudio,
} from './cloud-audio.js';
import type { AIProviderConfig } from '@/types/config';

test('supportsCloudAudio only detects verified OpenAI providers and fails closed for generic openai-compatible', t => {
	const openaiConfig: AIProviderConfig = {
		name: 'openai',
		sdkProvider: 'openai',
		models: ['gpt-4o'],
		config: { apiKey: 'sk-test' },
	};
	t.deepEqual(supportsCloudAudio(openaiConfig), { stt: true, tts: true });

	const openaiWithBaseUrlConfig: AIProviderConfig = {
		name: 'openai',
		sdkProvider: 'openai',
		models: ['gpt-4o'],
		config: { baseURL: 'https://api.openai.com/v1', apiKey: 'sk-test' },
	};
	t.deepEqual(supportsCloudAudio(openaiWithBaseUrlConfig), { stt: true, tts: true });

	// Generic openai-compatible providers without confirmed /v1/audio endpoints must fail closed
	const ollamaConfig: AIProviderConfig = {
		name: 'ollama',
		sdkProvider: 'openai-compatible',
		models: ['llama3'],
		config: { baseURL: 'http://localhost:11434/v1' },
	};
	t.deepEqual(supportsCloudAudio(ollamaConfig), { stt: false, tts: false });

	const openrouterConfig: AIProviderConfig = {
		name: 'openrouter',
		sdkProvider: 'openai-compatible',
		models: ['meta-llama/llama-3-70b-instruct'],
		config: { baseURL: 'https://openrouter.ai/api/v1', apiKey: 'sk-or' },
	};
	t.deepEqual(supportsCloudAudio(openrouterConfig), { stt: false, tts: false });

	const deceptiveHostConfig: AIProviderConfig = {
		name: 'openai',
		sdkProvider: 'openai',
		models: ['gpt-4o'],
		config: { baseURL: 'https://evil.example/api.openai.com/v1', apiKey: 'sk-test' },
	};
	t.deepEqual(supportsCloudAudio(deceptiveHostConfig), { stt: false, tts: false });

	const insecureOpenAIConfig: AIProviderConfig = {
		name: 'openai',
		sdkProvider: 'openai',
		models: ['gpt-4o'],
		config: { baseURL: 'http://api.openai.com/v1', apiKey: 'sk-test' },
	};
	t.deepEqual(supportsCloudAudio(insecureOpenAIConfig), { stt: false, tts: false });

	const anthropicConfig: AIProviderConfig = {
		name: 'anthropic',
		sdkProvider: 'anthropic',
		models: ['claude-3-5-sonnet-20241022'],
		config: { apiKey: 'sk-ant' },
	};
	t.deepEqual(supportsCloudAudio(anthropicConfig), { stt: false, tts: false });

	t.deepEqual(supportsCloudAudio(null), { stt: false, tts: false });
});

test('transcribeCloudAudio throws CloudAudioUnsupportedError for non-cloud providers', async t => {
	const anthropicConfig: AIProviderConfig = {
		name: 'anthropic',
		sdkProvider: 'anthropic',
		models: ['claude-3'],
		config: { apiKey: 'sk-ant' },
	};

	await t.throwsAsync(
		async () => {
			await transcribeCloudAudio('/tmp/fake.wav', {
				providerConfig: anthropicConfig,
			});
		},
		{ instanceOf: CloudAudioUnsupportedError },
	);
});

test('transcribeCloudAudio reports missing credentials before reading the file', async t => {
	const openaiConfig: AIProviderConfig = {
		name: 'openai',
		sdkProvider: 'openai',
		models: ['gpt-4o'],
		config: {},
	};

	const err = await t.throwsAsync(
		transcribeCloudAudio('/tmp/missing.wav', {providerConfig: openaiConfig}),
		{instanceOf: CloudAudioError},
	);
	t.is((err as CloudAudioError).code, 'MISSING_API_KEY');
});

test('transcribeCloudAudio successfully posts to transcription endpoint and parses text', async t => {
	const tmpAudio = join(tmpdir(), `test-audio-${Date.now()}.wav`);
	writeFileSync(tmpAudio, Buffer.from('RIFF mock wav data'));

	const openaiConfig: AIProviderConfig = {
		name: 'openai',
		sdkProvider: 'openai',
		models: ['gpt-4o'],
		config: { apiKey: 'sk-test-key', baseURL: 'https://api.openai.com/v1' },
	};

	let capturedUrl = '';
	let capturedAuth = '';
	let model: FormDataEntryValue | null = null;

	const mockFetch = (async (url: string | URL | Request, init?: RequestInit) => {
		capturedUrl = String(url);
		model = (init?.body as FormData).get('model');
		capturedAuth = String(
			(init?.headers as Record<string, string>)?.Authorization,
		);
		return new Response(JSON.stringify({ text: 'transcribed speech from cloud' }), {
			status: 200,
			headers: { 'Content-Type': 'application/json' },
		});
	}) as typeof fetch;

	try {
		const text = await transcribeCloudAudio(tmpAudio, {
			providerConfig: openaiConfig,
			fetchFn: mockFetch,
		});

		t.is(text, 'transcribed speech from cloud');
		t.is(capturedUrl, 'https://api.openai.com/v1/audio/transcriptions');
		t.is(capturedAuth, 'Bearer sk-test-key');
		t.is(model, 'gpt-transcribe');
	} finally {
		if (existsSync(tmpAudio)) unlinkSync(tmpAudio);
	}
});

test('transcribeCloudAudio throws ABORTED error when AbortSignal triggers', async t => {
	const tmpAudio = join(tmpdir(), `test-audio-abort-${Date.now()}.wav`);
	writeFileSync(tmpAudio, Buffer.from('RIFF mock wav data'));

	const openaiConfig: AIProviderConfig = {
		name: 'openai',
		sdkProvider: 'openai',
		models: ['gpt-4o'],
		config: { apiKey: 'sk-test-key' },
	};

	const abortController = new AbortController();
	const mockSlowFetch = (async () => {
		abortController.abort();
		const err = new Error('The operation was aborted');
		err.name = 'AbortError';
		throw err;
	}) as typeof fetch;

	try {
		const err = await t.throwsAsync(
			async () => {
				await transcribeCloudAudio(tmpAudio, {
					providerConfig: openaiConfig,
					fetchFn: mockSlowFetch,
					signal: abortController.signal,
				});
			},
			{ instanceOf: CloudAudioError },
		);
		t.is((err as CloudAudioError).code, 'ABORTED');
	} finally {
		if (existsSync(tmpAudio)) unlinkSync(tmpAudio);
	}
});

test('transcribeCloudAudio reports HTTP failures', async t => {
	const tmpAudio = join(tmpdir(), `test-audio-http-${Date.now()}.wav`);
	writeFileSync(tmpAudio, Buffer.from('RIFF mock wav data'));
	const openaiConfig: AIProviderConfig = {
		name: 'openai',
		sdkProvider: 'openai',
		models: ['gpt-4o'],
		config: {apiKey: 'sk-test-key'},
	};

	try {
		const err = await t.throwsAsync(
			transcribeCloudAudio(tmpAudio, {
				providerConfig: openaiConfig,
				fetchFn: (async () => new Response('bad request', {status: 400})) as typeof fetch,
			}),
			{instanceOf: CloudAudioError},
		);
		t.is((err as CloudAudioError).code, 'HTTP_ERROR');
	} finally {
		if (existsSync(tmpAudio)) unlinkSync(tmpAudio);
	}
});

async function realtimeServer(t: ExecutionContext, respond: (socket: WebSocket, request: string) => void) {
	const server = new WebSocketServer({host: '127.0.0.1', port: 0});
	await once(server, 'listening');
	const address = server.address();
	if (typeof address === 'string' || !address) throw new Error('Missing server port');
	const output = join(tmpdir(), `test-tts-${address.port}.wav`);
	t.teardown(() => {
		for (const client of server.clients) client.terminate();
		server.close();
		if (existsSync(output)) unlinkSync(output);
	});
	server.on('connection', socket => {
		socket.once('message', data => respond(socket, data.toString()));
	});
	return {output, connect: () => new WebSocket(`ws://127.0.0.1:${address.port}`)};
}

test('synthesizeCloudSpeech successfully posts to speech endpoint and writes output file', async t => {

	const openaiConfig: AIProviderConfig = {
		name: 'openai',
		sdkProvider: 'openai',
		models: ['gpt-4o'],
		config: { apiKey: 'sk-test-key', baseURL: 'https://api.openai.com/v1' },
	};

	let capturedBody = '';

	const {output, connect} = await realtimeServer(t, (socket, request) => {
		capturedBody = request;
		for (const delta of ['AQI=', 'AwQ=']) {
			socket.send(JSON.stringify({type: 'response.output_audio.delta', delta}));
		}
		socket.send(JSON.stringify({type: 'response.done', response: {status: 'completed'}}));
	});
	await synthesizeCloudSpeech('hello world', output, {
		providerConfig: openaiConfig,
		voice: 'echo',
		connect: (url, options) => {
			t.is(url, 'wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1-mini');
			t.is(options.headers?.Authorization, 'Bearer sk-test-key');
			return connect();
		},
	});
	const request = JSON.parse(capturedBody);
	t.is(request.type, 'response.create');
	t.is(request.response.input[0].content[0].text, 'hello world');
	t.is(request.response.audio.output.voice, 'echo');
	t.deepEqual(request.response.audio.output.format, {type: 'audio/pcm', rate: 24000});
	const wav = readFileSync(output);
	t.is(wav.toString('ascii', 0, 4), 'RIFF');
	t.is(wav.toString('ascii', 8, 12), 'WAVE');
	t.is(wav.readUInt32LE(24), 24000);
	t.is(wav.readUInt32LE(40), 4);
	t.deepEqual(wav.subarray(44), Buffer.from([1, 2, 3, 4]));
});

test('synthesizeCloudSpeech reports request failures', async t => {
	const openaiConfig: AIProviderConfig = {
		name: 'openai',
		sdkProvider: 'openai',
		models: ['gpt-4o'],
		config: {apiKey: 'sk-test-key'},
	};

	const err = await t.throwsAsync(
		synthesizeCloudSpeech('hello world', join(tmpdir(), 'unused.wav'), {
			providerConfig: openaiConfig,
			connect: () => {
				throw new Error('network unavailable');
			},
		}),
		{instanceOf: CloudAudioError},
	);
	t.is((err as CloudAudioError).code, 'NETWORK_ERROR');
});

for (const [scenario, code] of [
	['early close', 'NETWORK_ERROR'],
	['incomplete', 'API_ERROR'],
	['error', 'API_ERROR'],
	['abort', 'ABORTED'],
	['timeout', 'ABORTED'],
	['empty', 'INVALID_AUDIO'],
] as const) {
	test(`cloud speech never saves partial output on ${scenario}`, async t => {
		const controller = new AbortController();
		const {output, connect} = await realtimeServer(t, socket => {
			if (scenario !== 'empty') {
				socket.send(JSON.stringify({type: 'response.output_audio.delta', delta: 'AQI='}));
			}
			switch (scenario) {
				case 'early close': socket.close(); break;
				case 'abort': controller.abort(); break;
				case 'timeout': break;
				case 'error': socket.send(JSON.stringify({type: 'error', error: {message: 'invalid voice'}})); break;
				default: socket.send(JSON.stringify({type: 'response.done', response: {status: scenario === 'empty' ? 'completed' : 'incomplete'}}));
			}
		});
		const err = await t.throwsAsync(synthesizeCloudSpeech('hello', output, {
			providerConfig: {name: 'openai', models: [], config: {apiKey: 'test'}},
			connect,
			signal: controller.signal,
			timeoutMs: scenario === 'timeout' ? 100 : 3000,
		}), {instanceOf: CloudAudioError});
		t.is(err.code, code);
		t.false(existsSync(output));
	});
}
