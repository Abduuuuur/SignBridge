
import Camera from "./components/Camera";
import DatasetDashboard from "./components/DatasetDashboard";

function App() {
  return (
    <main>
      <h1 style={{ textAlign: "center" }}>
        SignBridge
      </h1>

      <p style={{ textAlign: "center" }}>
        AI-powered French Sign Language Recognition
      </p>
      <DatasetDashboard />
      <Camera />
    </main>
  );
}

export default App;
