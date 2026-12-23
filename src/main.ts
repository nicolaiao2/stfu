import '@fontsource/bungee/400.css';
import '@fontsource/permanent-marker/400.css';
import '@fontsource/rubik-wet-paint/400.css';
import '@fontsource/sedgwick-ave-display/400.css';
import '@fontsource-variable/rubik/index.css';
import './app.css';
import { mount } from 'svelte';
import App from './App.svelte';

mount(App, { target: document.getElementById('app')! });
