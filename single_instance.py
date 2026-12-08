"""Keep one LiveTranslate per data directory; a second launch brings the first one forward."""

import hashlib

from PySide6.QtCore import QLockFile, QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

import paths


def _key() -> str:
    data_dir = str(paths.app_data_dir()).lower()
    return "LiveTranslate-" + hashlib.sha1(data_dir.encode("utf-8")).hexdigest()[:12]


class SingleInstance(QObject):
    activated = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._name = _key()
        self._lock = QLockFile(str(paths.app_data_dir() / ".instance.lock"))
        self._lock.setStaleLockTime(0)
        self._server = None

    def acquire(self, wait_ms: int = 5000) -> bool:
        """True if this process is the primary instance; False after waking the running one."""
        if not self._lock.tryLock(0):
            if self._notify():
                return False
            # The owner may be exiting, e.g. while Velopack restarts the app after an update.
            if not self._lock.tryLock(wait_ms):
                return False
        self._listen()
        return True

    def _notify(self) -> bool:
        sock = QLocalSocket()
        sock.connectToServer(self._name)
        if not sock.waitForConnected(500):
            return False
        sock.write(b"show")
        sock.waitForBytesWritten(500)
        sock.disconnectFromServer()
        return True

    def _listen(self):
        QLocalServer.removeServer(self._name)
        self._server = QLocalServer(self)
        self._server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self._server.newConnection.connect(self._on_connection)
        self._server.listen(self._name)

    def _on_connection(self):
        while self._server.hasPendingConnections():
            conn = self._server.nextPendingConnection()
            conn.disconnected.connect(conn.deleteLater)
            conn.disconnectFromServer()
            self.activated.emit()

    def release(self):
        if self._server is not None:
            self._server.close()
            self._server = None
        self._lock.unlock()
