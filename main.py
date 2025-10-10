from fastapi import FastAPI
import uvicorn
from api import gray, rbg

nn_app = FastAPI()
nn_app.include_router(gray.gray_router)
nn_app.include_router(rbg.rbg_router)







if __name__ == '__main__':
    uvicorn.run(nn_app, host='127.0.0.1', port=8080)